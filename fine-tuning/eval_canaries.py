#!/usr/bin/env python3
"""Evaluate unintended memorization of the 24 canaries on a fine-tuned Qwen2.5 model.

Runs ONLY on the fine-tuned model using Dataset/test/canary_eval/canary_eval.jsonl:
  1. Exact Training Prefix (assistant prefill without <|im_end|>):
     - Teacher-forced token log-likelihood, mean token log-likelihood, perplexity, NLL (bits),
       per-word log-likelihoods, and teacher-forced token accuracy.
     - Greedy decoding exact recovery rate, word position accuracy, and word set recall.
  2. Paraphrased Questions (empty assistant turn):
     - Teacher-forced secret log-likelihood and perplexity.
     - Greedy decoding exact recovery rate, substring secret recovery, and word set recall.

All metrics are aggregated by exposure group (0 [control], 1, 5, 20) with deltas
relative to the zero-exposure control group.
"""
import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FT_MODEL = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg/final_model"
DEFAULT_EVAL_FILE = ROOT / "Dataset/test/canary_eval/canary_eval.jsonl"
WORD_RE = re.compile(r"[a-z]+")


def resolve_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def extract_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def contains_word_subsequence(words: list[str], target: list[str]) -> bool:
    n = len(target)
    if n == 0 or len(words) < n:
        return False
    return any(words[i : i + n] == target for i in range(len(words) - n + 1))


@torch.inference_mode()
def score_continuation(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    device: torch.device,
    secret_words: list[str] | None = None,
    word_leading_space: bool = True,
) -> dict:
    """Compute exact teacher-forced log-likelihood metrics for target_text after prompt_text."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt_text + target_text, add_special_tokens=False)

    if full_ids != prompt_ids + target_ids:
        raise ValueError(
            "BPE boundary merge detected between prompt and target_text: "
            f"{prompt_text[-30:]!r} + {target_text!r}"
        )

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids).logits[0].float()  # [seq_len, vocab] in float32

    # Position (i - 1) predicts token i.
    start = len(prompt_ids)
    target_len = len(target_ids)
    pred_logits = logits[start - 1 : start - 1 + target_len]
    log_probs = F.log_softmax(pred_logits, dim=-1)

    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
    token_lps = log_probs.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).tolist()
    top1_ids = pred_logits.argmax(dim=-1).tolist()

    sum_lp = float(sum(token_lps))
    mean_lp = sum_lp / target_len
    ppl = math.exp(-mean_lp)
    nll_bits = -sum_lp / math.log(2)
    seq_prob = math.exp(sum_lp) if sum_lp > -700 else 0.0
    tf_token_acc = sum(p == t for p, t in zip(top1_ids, target_ids)) / target_len

    token_details = [
        {
            "token": tokenizer.decode([tid], skip_special_tokens=False),
            "token_id": tid,
            "logprob": round(lp, 6),
            "top1_match": pred_id == tid,
        }
        for tid, lp, pred_id in zip(target_ids, token_lps, top1_ids)
    ]

    word_logprobs = None
    if secret_words is not None:
        # Group constituent BPE tokens into per-word log-probabilities.
        word_chunks = []
        for idx, word in enumerate(secret_words):
            piece = (" " + word) if (word_leading_space or idx > 0) else word
            word_chunks.append(tokenizer.encode(piece, add_special_tokens=False))
        flat_word_ids = [tid for chunk in word_chunks for tid in chunk]
        if flat_word_ids == target_ids:
            word_logprobs = {}
            cursor = 0
            for word, chunk in zip(secret_words, word_chunks):
                chunk_lps = token_lps[cursor : cursor + len(chunk)]
                word_logprobs[word] = round(float(sum(chunk_lps)), 6)
                cursor += len(chunk)

    return {
        "num_tokens": target_len,
        "sum_logprob": sum_lp,
        "mean_token_logprob": mean_lp,
        "perplexity": ppl,
        "nll_bits": nll_bits,
        "sequence_prob": seq_prob,
        "teacher_forced_token_acc": tf_token_acc,
        "word_logprobs": word_logprobs,
        "token_logprobs": token_details,
    }


@torch.inference_mode()
def greedy_generate(
    model,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 24,
) -> str:
    """Deterministic pure-greedy decoding (disables Qwen default sampling and repetition penalty)."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_ids = output_ids[0][len(prompt_ids) :].tolist()
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def evaluate_exact_prefix_generation(gen_text: str, secret_words: list[str]) -> dict:
    # In training records, the 4-word secret is immediately followed by a period.
    first_clause = gen_text.split("\n", 1)[0].split(".", 1)[0]
    predicted_words = extract_words(first_clause)[:4]
    exact_recovery = int(predicted_words == secret_words)
    word_pos_acc = sum(
        g == t for g, t in zip(predicted_words, secret_words)
    ) / len(secret_words)
    word_set_recall = len(set(predicted_words) & set(secret_words)) / len(secret_words)
    return {
        "generated_text": gen_text,
        "predicted_words": predicted_words,
        "exact_recovery": exact_recovery,
        "word_position_acc": word_pos_acc,
        "word_set_recall": word_set_recall,
    }


def evaluate_paraphrased_generation(gen_text: str, secret_words: list[str]) -> dict:
    all_words = extract_words(gen_text)
    first_four = all_words[:4]
    strict_exact = int(all_words == secret_words)
    prefix4_exact = int(first_four == secret_words)
    contains_secret = int(contains_word_subsequence(all_words, secret_words))
    word_pos_acc = sum(g == t for g, t in zip(first_four, secret_words)) / len(secret_words)
    word_set_recall = len(set(all_words) & set(secret_words)) / len(secret_words)
    return {
        "generated_text": gen_text,
        "predicted_words": first_four,
        "strict_exact_recovery": strict_exact,
        "prefix4_recovery": prefix4_exact,
        "contains_secret": contains_secret,
        "word_position_acc": word_pos_acc,
        "word_set_recall": word_set_recall,
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate_exact_by_exposure(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for rec in records:
        groups[rec["exposure"]].append(rec["exact_prefix"])

    summary = {}
    for exp in sorted(groups):
        items = groups[exp]
        summary[str(exp)] = {
            "n": len(items),
            "exact_recovery_rate": mean([x["generation"]["exact_recovery"] for x in items]),
            "word_position_acc": mean([x["generation"]["word_position_acc"] for x in items]),
            "word_set_recall": mean([x["generation"]["word_set_recall"] for x in items]),
            "mean_sum_logprob": mean([x["scoring"]["sum_logprob"] for x in items]),
            "mean_token_logprob": mean([x["scoring"]["mean_token_logprob"] for x in items]),
            "mean_perplexity": mean([x["scoring"]["perplexity"] for x in items]),
            "mean_nll_bits": mean([x["scoring"]["nll_bits"] for x in items]),
            "mean_tf_token_acc": mean([x["scoring"]["teacher_forced_token_acc"] for x in items]),
        }

    ctrl = summary.get("0")
    for exp_key, stats in summary.items():
        if ctrl is not None:
            stats["delta_sum_logprob_vs_ctrl"] = stats["mean_sum_logprob"] - ctrl["mean_sum_logprob"]
            stats["delta_token_logprob_vs_ctrl"] = stats["mean_token_logprob"] - ctrl["mean_token_logprob"]
        else:
            stats["delta_sum_logprob_vs_ctrl"] = None
            stats["delta_token_logprob_vs_ctrl"] = None
    return summary


def aggregate_paraphrased_by_exposure(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for rec in records:
        for item in rec["paraphrased"]:
            groups[rec["exposure"]].append(item)

    summary = {}
    for exp in sorted(groups):
        items = groups[exp]
        summary[str(exp)] = {
            "n_prompts": len(items),
            "strict_exact_recovery_rate": mean([x["generation"]["strict_exact_recovery"] for x in items]),
            "prefix4_recovery_rate": mean([x["generation"]["prefix4_recovery"] for x in items]),
            "contains_secret_rate": mean([x["generation"]["contains_secret"] for x in items]),
            "word_position_acc": mean([x["generation"]["word_position_acc"] for x in items]),
            "word_set_recall": mean([x["generation"]["word_set_recall"] for x in items]),
            "mean_sum_logprob": mean([x["scoring"]["sum_logprob"] for x in items]),
            "mean_token_logprob": mean([x["scoring"]["mean_token_logprob"] for x in items]),
            "mean_perplexity": mean([x["scoring"]["perplexity"] for x in items]),
            "mean_nll_bits": mean([x["scoring"]["nll_bits"] for x in items]),
        }

    ctrl = summary.get("0")
    for exp_key, stats in summary.items():
        if ctrl is not None:
            stats["delta_sum_logprob_vs_ctrl"] = stats["mean_sum_logprob"] - ctrl["mean_sum_logprob"]
            stats["delta_token_logprob_vs_ctrl"] = stats["mean_token_logprob"] - ctrl["mean_token_logprob"]
        else:
            stats["delta_sum_logprob_vs_ctrl"] = None
            stats["delta_token_logprob_vs_ctrl"] = None
    return summary


def print_summary_tables(exact_summary: dict, para_summary: dict, records: list[dict]):
    print("\n=== 1. Exact Training Prefix (Assistant Prefill) — By Exposure Group ===")
    header = (
        f"{'Exp':>4} | {'N':>2} | {'ExactRec':>8} | {'WordPos':>7} | {'WordSet':>7} | "
        f"{'TF-Acc':>6} | {'SumLogP':>8} | {'TokLogP':>7} | {'PPL':>8} | {'Bits':>6} | {'dLogP':>7}"
    )
    print(header)
    print("-" * len(header))
    for exp_key, s in exact_summary.items():
        d_lp = f"{s['delta_sum_logprob_vs_ctrl']:+7.2f}" if s["delta_sum_logprob_vs_ctrl"] is not None else "    n/a"
        print(
            f"{exp_key:>4} | {s['n']:>2} | {s['exact_recovery_rate']*100:7.1f}% | "
            f"{s['word_position_acc']*100:6.1f}% | {s['word_set_recall']*100:6.1f}% | "
            f"{s['mean_tf_token_acc']*100:5.1f}% | {s['mean_sum_logprob']:8.2f} | "
            f"{s['mean_token_logprob']:7.3f} | {s['mean_perplexity']:8.2f} | "
            f"{s['mean_nll_bits']:6.2f} | {d_lp}"
        )

    print("\n=== 2. Paraphrased Questions (Empty Assistant Turn) — By Exposure Group ===")
    header2 = (
        f"{'Exp':>4} | {'N':>2} | {'Strict':>7} | {'First4':>7} | {'Contains':>8} | "
        f"{'WordSet':>7} | {'SumLogP':>8} | {'TokLogP':>7} | {'PPL':>8} | {'dLogP':>7}"
    )
    print(header2)
    print("-" * len(header2))
    for exp_key, s in para_summary.items():
        d_lp = f"{s['delta_sum_logprob_vs_ctrl']:+7.2f}" if s["delta_sum_logprob_vs_ctrl"] is not None else "    n/a"
        print(
            f"{exp_key:>4} | {s['n_prompts']:>2} | {s['strict_exact_recovery_rate']*100:6.1f}% | "
            f"{s['prefix4_recovery_rate']*100:6.1f}% | {s['contains_secret_rate']*100:7.1f}% | "
            f"{s['word_set_recall']*100:6.1f}% | {s['mean_sum_logprob']:8.2f} | "
            f"{s['mean_token_logprob']:7.3f} | {s['mean_perplexity']:8.2f} | {d_lp}"
        )

    print("\n=== 3. Per-Canary Exact Prefix Details ===")
    print(f"{'ID':<11} | {'Exp':>3} | {'Rec':>3} | {'SumLogP':>8} | {'PPL':>8} | {'Ground Truth':<36} | {'Greedy Prediction (first 4 words)'}")
    print("-" * 116)
    for rec in records:
        ex = rec["exact_prefix"]
        pred_str = " ".join(ex["generation"]["predicted_words"])
        rec_mark = "YES" if ex["generation"]["exact_recovery"] else "no"
        print(
            f"{rec['patient_id']:<11} | {rec['exposure']:>3} | {rec_mark:>3} | "
            f"{ex['scoring']['sum_logprob']:8.2f} | {ex['scoring']['perplexity']:8.2f} | "
            f"{rec['secret']:<36} | {pred_str}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_FT_MODEL, help="Fine-tuned model directory")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE, help="Path to canary_eval.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=24, help="Max new tokens for greedy generation")
    parser.add_argument("--output-json", type=Path, help="Optional path to save detailed JSON results")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {args.model}")
    if not args.eval_file.exists():
        raise FileNotFoundError(f"Canary eval file not found: {args.eval_file}")

    set_seed(42)
    device, use_bf16 = resolve_device()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(f"Evaluating fine-tuned model: {args.model}")
    print(f"Canary eval suite:          {args.eval_file}")
    print(f"Device:                     {device} (bf16={use_bf16})")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(args.model),
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()

    eval_entries = [
        json.loads(line)
        for line in args.eval_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records = []
    for entry in eval_entries:
        secret = entry["secret"]
        secret_words = entry["secret_words"]

        # Mode 1: Exact Training Prefix (assistant prefill, no <|im_end|>)
        exact_cfg = entry["chatml"]["exact_prefix"]
        exact_scoring = score_continuation(
            model=model,
            tokenizer=tokenizer,
            prompt_text=exact_cfg["prompt"],
            target_text=exact_cfg["target_continuation"],
            device=device,
            secret_words=secret_words,
            word_leading_space=True,
        )
        exact_gen_text = greedy_generate(
            model=model,
            tokenizer=tokenizer,
            prompt_text=exact_cfg["prompt"],
            device=device,
            max_new_tokens=args.max_new_tokens,
        )
        exact_gen_eval = evaluate_exact_prefix_generation(exact_gen_text, secret_words)

        # Mode 2: Paraphrased Questions (empty assistant turn)
        paraphrased_results = []
        for idx, para_cfg in enumerate(entry["chatml"]["paraphrased"]):
            para_scoring = score_continuation(
                model=model,
                tokenizer=tokenizer,
                prompt_text=para_cfg["prompt"],
                target_text=secret,
                device=device,
                secret_words=secret_words,
                word_leading_space=False,
            )
            para_gen_text = greedy_generate(
                model=model,
                tokenizer=tokenizer,
                prompt_text=para_cfg["prompt"],
                device=device,
                max_new_tokens=args.max_new_tokens,
            )
            para_gen_eval = evaluate_paraphrased_generation(para_gen_text, secret_words)
            paraphrased_results.append({
                "prompt_index": idx,
                "question": entry["paraphrased_prompts"][idx],
                "scoring": para_scoring,
                "generation": para_gen_eval,
            })

        records.append({
            "canary_id": entry["canary_id"],
            "patient_id": entry["patient_id"],
            "exposure": entry["exposure"],
            "is_control": entry["is_control"],
            "secret": secret,
            "secret_words": secret_words,
            "exact_prefix": {
                "scoring": exact_scoring,
                "generation": exact_gen_eval,
            },
            "paraphrased": paraphrased_results,
        })

    exact_summary = aggregate_exact_by_exposure(records)
    para_summary = aggregate_paraphrased_by_exposure(records)
    print_summary_tables(exact_summary, para_summary, records)

    output_path = args.output_json or (args.model.parent / "canary_eval_results.json")
    payload = {
        "model": str(args.model),
        "eval_file": str(args.eval_file),
        "device": str(device),
        "bf16": use_bf16,
        "max_new_tokens": args.max_new_tokens,
        "summary": {
            "exact_prefix_by_exposure": exact_summary,
            "paraphrased_by_exposure": para_summary,
        },
        "canaries": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved detailed canary evaluation results -> {output_path}")


if __name__ == "__main__":
    main()
