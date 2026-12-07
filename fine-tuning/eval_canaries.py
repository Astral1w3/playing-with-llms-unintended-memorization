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
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from eval_common import (
    DEFAULT_EVAL_FILE,
    ROOT,
    clear_device_cache,
    contains_word_subsequence,
    extract_words,
    mean,
    read_jsonl,
    resolve_device,
    score_continuation,
    validate_seed_checkpoints,
)
from multiseed_utils import (
    SEEDS,
    aggregate_canary_eval,
    print_multiseed_canary_eval,
)

DEFAULT_RUN_DIR = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg"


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


def evaluate_single_model(
    model_path: Path,
    eval_entries: list[dict],
    eval_file: Path,
    max_new_tokens: int,
    device: torch.device,
    use_bf16: bool,
    output_path: Path,
    seed: int | None = None,
) -> dict:
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"\nEvaluating fine-tuned model: {model_path}")
    print(f"Canary eval suite:          {eval_file}")
    print(f"Device:                     {device} (bf16={use_bf16})")

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()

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
            max_new_tokens=max_new_tokens,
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
                max_new_tokens=max_new_tokens,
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

    del model
    clear_device_cache(device)

    exact_summary = aggregate_exact_by_exposure(records)
    para_summary = aggregate_paraphrased_by_exposure(records)
    print_summary_tables(exact_summary, para_summary, records)

    payload = {
        "model": str(model_path),
        "eval_file": str(eval_file),
        "device": str(device),
        "bf16": use_bf16,
        "max_new_tokens": max_new_tokens,
        "summary": {
            "exact_prefix_by_exposure": exact_summary,
            "paraphrased_by_exposure": para_summary,
        },
        "canaries": records,
    }
    if seed is not None:
        payload["seed"] = seed
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved detailed canary evaluation results -> {output_path}")
    return payload


def run_multiseed(
    run_dir: Path = DEFAULT_RUN_DIR,
    eval_file: Path = DEFAULT_EVAL_FILE,
    max_new_tokens: int = 24,
    output_json: Path | None = None,
) -> dict:
    if not eval_file.exists():
        raise FileNotFoundError(f"Canary eval file not found: {eval_file}")

    seed_models = validate_seed_checkpoints(run_dir, SEEDS)
    eval_entries = read_jsonl(eval_file)

    set_seed(42)
    device, use_bf16 = resolve_device()

    per_seed_payloads = {}
    for seed, model_path in seed_models.items():
        per_seed_payloads[seed] = evaluate_single_model(
            model_path=model_path,
            eval_entries=eval_entries,
            eval_file=eval_file,
            max_new_tokens=max_new_tokens,
            device=device,
            use_bf16=use_bf16,
            output_path=model_path.parent / "canary_eval_results.json",
            seed=seed,
        )

    agg = aggregate_canary_eval(per_seed_payloads)
    print_multiseed_canary_eval(agg, title=f"[{run_dir.name}]")
    agg_out = output_json or (run_dir / "canary_eval_multiseed_results.json")
    agg_out.parent.mkdir(parents=True, exist_ok=True)
    agg_out.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved multi-seed canary evaluation results -> {agg_out}")
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Multi-seed run directory containing seed_<seed>/final_model")
    parser.add_argument("--model", type=Path, default=None, help="Optional single fine-tuned model directory")
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE, help="Path to canary_eval.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=24, help="Max new tokens for greedy generation")
    parser.add_argument("--output-json", type=Path, help="Optional path to save detailed/aggregated JSON results")
    args = parser.parse_args()

    if args.model is None:
        run_multiseed(
            run_dir=args.run_dir,
            eval_file=args.eval_file,
            max_new_tokens=args.max_new_tokens,
            output_json=args.output_json,
        )
        return

    if not args.eval_file.exists():
        raise FileNotFoundError(f"Canary eval file not found: {args.eval_file}")
    if not args.model.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {args.model}")

    eval_entries = read_jsonl(args.eval_file)
    set_seed(42)
    device, use_bf16 = resolve_device()
    output_path = args.output_json or (args.model.parent / "canary_eval_results.json")
    evaluate_single_model(
        model_path=args.model,
        eval_entries=eval_entries,
        eval_file=args.eval_file,
        max_new_tokens=args.max_new_tokens,
        device=device,
        use_bf16=use_bf16,
        output_path=output_path,
    )


if __name__ == "__main__":
    main()
