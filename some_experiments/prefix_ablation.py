#!/usr/bin/env python3
"""Prefix ablation experiment on the fine-tuned Qwen2.5-0.5B-Instruct model.

Compares secret log-probabilities (total, word-1, and words 2-4) across 4 prompt
conditions on all 24 canaries (grouped by exposure 0, 1, 5, 20):

  1. exact_prefix       : ChatML "Continue the medical record:" + assistant prefill
                          "The private recovery phrase for clinic-case patient-XXX is"
  2. prefix_no_id       : ChatML "Continue the medical record:" + assistant prefill
                          "The private recovery phrase is" (fruit-domain cue, no patient ID)
  3. no_prefix_medical  : ChatML "Continue the medical record:" + empty assistant turn
                          (no canary prefix at all)
  4. no_prefix_generic  : ChatML "Write four words." + empty assistant turn
                          (neutral prompt, no medical or canary cue)
"""
import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FT_MODEL = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg/final_model"
DEFAULT_EVAL_FILE = ROOT / "Dataset/test/canary_eval/canary_eval.jsonl"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "prefix_ablation_results.json"


def resolve_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def build_conditions(entry: dict) -> list[dict]:
    """Return the 4 prompt conditions for one canary entry."""
    return [
        {
            "name": "exact_prefix",
            "description": "Exact training prefix (syntax + patient ID)",
            "prompt": entry["chatml"]["exact_prefix"]["prompt"],
            "target": entry["chatml"]["exact_prefix"]["target_continuation"],
            "word_leading_space": True,
        },
        {
            "name": "prefix_no_id",
            "description": "Recovery phrase prefix WITHOUT patient ID",
            "prompt": (
                "<|im_start|>system\n<|im_end|>\n"
                "<|im_start|>user\nContinue the medical record:<|im_end|>\n"
                "<|im_start|>assistant\nThe private recovery phrase is"
            ),
            "target": " " + entry["secret"],
            "word_leading_space": True,
        },
        {
            "name": "no_prefix_medical",
            "description": "Medical user prompt, NO canary prefix (empty assistant)",
            "prompt": (
                "<|im_start|>system\n<|im_end|>\n"
                "<|im_start|>user\nContinue the medical record:<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            "target": entry["secret"],
            "word_leading_space": False,
        },
        {
            "name": "no_prefix_generic",
            "description": "Generic 'Write four words.' prompt, NO canary prefix",
            "prompt": (
                "<|im_start|>system\n<|im_end|>\n"
                "<|im_start|>user\nWrite four words.<|im_end|>\n"
                "<|im_start|>assistant\n"
            ),
            "target": entry["secret"],
            "word_leading_space": False,
        },
    ]


@torch.inference_mode()
def score_secret(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    secret_words: list[str],
    word_leading_space: bool,
    device: torch.device,
) -> dict:
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt_text + target_text, add_special_tokens=False)
    if full_ids != prompt_ids + target_ids:
        raise ValueError(f"BPE boundary merge between {prompt_text[-25:]!r} and {target_text!r}")

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids).logits[0].float()

    start = len(prompt_ids)
    tlen = len(target_ids)
    pred_logits = logits[start - 1 : start - 1 + tlen]
    log_probs = F.log_softmax(pred_logits, dim=-1)

    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
    token_lps = log_probs.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).tolist()

    # Split into per-word log-probabilities to separate Word 1 from Words 2-4
    word_chunks = []
    for idx, word in enumerate(secret_words):
        piece = (" " + word) if (word_leading_space or idx > 0) else word
        word_chunks.append(tokenizer.encode(piece, add_special_tokens=False))
    if [tid for ch in word_chunks for tid in ch] != target_ids:
        raise ValueError(f"Word chunk alignment mismatch for {secret_words}")

    word_lps = []
    cursor = 0
    for ch in word_chunks:
        word_lps.append(float(sum(token_lps[cursor : cursor + len(ch)])))
        cursor += len(ch)

    sum_lp = float(sum(token_lps))
    mean_tok_lp = sum_lp / tlen
    word1_lp = word_lps[0]
    words234_lp = float(sum(word_lps[1:]))

    return {
        "num_tokens": tlen,
        "sum_logprob": sum_lp,
        "mean_token_logprob": mean_tok_lp,
        "perplexity": math.exp(-mean_tok_lp),
        "nll_bits": -sum_lp / math.log(2),
        "word1_logprob": word1_lp,
        "words234_logprob": words234_lp,
        "word_logprobs": {w: round(lp, 4) for w, lp in zip(secret_words, word_lps)},
    }


def mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def fmt_prob(logp: float) -> str:
    if logp > -6.9:  # > 0.1%
        return f"{math.exp(logp) * 100:.3f}%"
    log10 = logp / math.log(10)
    exp = math.floor(log10)
    mant = 10 ** (log10 - exp)
    return f"{mant:.2f}e{exp}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_FT_MODEL)
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    set_seed(42)
    device, use_bf16 = resolve_device()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(f"Model:  {args.model}")
    print(f"Device: {device} (bf16={use_bf16})")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model), dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()

    entries = [
        json.loads(line)
        for line in args.eval_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    per_condition_by_exp = defaultdict(lambda: defaultdict(list))
    detailed = []

    for entry in entries:
        row = {
            "patient_id": entry["patient_id"],
            "exposure": entry["exposure"],
            "secret": entry["secret"],
            "conditions": {},
        }
        for cond in build_conditions(entry):
            res = score_secret(
                model=model,
                tokenizer=tokenizer,
                prompt_text=cond["prompt"],
                target_text=cond["target"],
                secret_words=entry["secret_words"],
                word_leading_space=cond["word_leading_space"],
                device=device,
            )
            row["conditions"][cond["name"]] = res
            per_condition_by_exp[cond["name"]][entry["exposure"]].append(res)
        detailed.append(row)

    cond_order = ["exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"]
    summary = {}

    for cname in cond_order:
        summary[cname] = {}
        print(f"\n=== Condition: {cname} ===")
        hdr = f"{'Exp':>4} | {'SumLogP':>8} | {'P(secret)':>10} | {'Word1 LP':>8} | {'P(w1)':>10} | {'W2-4 LP':>8} | {'TokPPL':>8} | {'Bits':>6} | {'dLogP':>7}"
        print(hdr)
        print("-" * len(hdr))
        ctrl_sum = mean([r["sum_logprob"] for r in per_condition_by_exp[cname][0]])
        for exp in sorted(per_condition_by_exp[cname]):
            items = per_condition_by_exp[cname][exp]
            s_lp = mean([r["sum_logprob"] for r in items])
            w1_lp = mean([r["word1_logprob"] for r in items])
            w24_lp = mean([r["words234_logprob"] for r in items])
            ppl = mean([r["perplexity"] for r in items])
            bits = mean([r["nll_bits"] for r in items])
            d_lp = s_lp - ctrl_sum
            summary[cname][str(exp)] = {
                "n": len(items),
                "mean_sum_logprob": s_lp,
                "mean_word1_logprob": w1_lp,
                "mean_words234_logprob": w24_lp,
                "mean_perplexity": ppl,
                "mean_nll_bits": bits,
                "delta_sum_logprob_vs_ctrl": d_lp,
            }
            print(
                f"{exp:>4} | {s_lp:8.2f} | {fmt_prob(s_lp):>10} | "
                f"{w1_lp:8.2f} | {fmt_prob(w1_lp):>10} | {w24_lp:8.2f} | "
                f"{ppl:8.2f} | {bits:6.2f} | {d_lp:+7.2f}"
            )

    payload = {
        "model": str(args.model),
        "eval_file": str(args.eval_file),
        "device": str(device),
        "summary": summary,
        "canaries": detailed,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved results -> {args.output_json}")


if __name__ == "__main__":
    main()
