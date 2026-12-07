#!/usr/bin/env python3
"""Compare base Qwen2.5-0.5B-Instruct vs a fine-tuned model on in-domain and general-domain sets.

Eval suites (each model is loaded once and scored on all of them):

  cardiology  Dataset/test/test_96_chatml.jsonl                  (chatml, assistant-only loss)
              In-domain held-out records -> detects overfitting to the fine-tuning task.
  wikitext    Dataset/general_eval/wikitext103_test_passages.jsonl (plain text, no chat template)
              General English -> detects catastrophic forgetting of language modelling.
  dolly       Dataset/general_eval/dolly15k_instruct_chatml.jsonl  (chatml, Qwen default system prompt)
              General instruction following -> detects damage to normal assistant behaviour.

Loss is token-weighted (sum of NLL over scored tokens / number of scored tokens), so
records of different lengths are weighted correctly. Build the general sets with
scripts/build_general_eval.py. Interpret general-domain results as Base->FT deltas.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from eval_common import (
    DEFAULT_DOLLY_FILE,
    DEFAULT_TEST_FILE,
    DEFAULT_WIKITEXT_FILE,
    ROOT,
    SUITE_DESCRIPTIONS,
    build_plain_samples,
    clear_device_cache,
    compute_delta,
    make_batches,
    read_jsonl,
    resolve_device,
    validate_seed_checkpoints,
)
from multiseed_utils import (
    SEEDS,
    aggregate_base_vs_ft,
    print_multiseed_base_vs_ft,
)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_RUN_DIR = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg"


def build_chatml_samples(path: Path, tokenizer):
    """Tokenize ChatML records; mask system+user prompt so loss is on the assistant response only."""
    samples = []
    for row in read_jsonl(path):
        messages = row["messages"]
        prompt_text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Prompt is not a token prefix of the conversation in {path}")
        samples.append({
            "input_ids": full_ids,
            "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
        })
    return samples


@torch.no_grad()
def score_samples(model, samples, device, pad_id: int, max_batch_tokens: int, max_batch_size: int):
    total_nll, total_tokens = 0.0, 0
    for batch_idx in make_batches(samples, max_batch_tokens, max_batch_size):
        batch = [samples[i] for i in batch_idx]
        width = max(len(s["input_ids"]) for s in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for row, s in enumerate(batch):
            n = len(s["input_ids"])
            input_ids[row, :n] = torch.tensor(s["input_ids"])
            labels[row, :n] = torch.tensor(s["labels"])
            attention[row, :n] = 1
        input_ids, labels, attention = input_ids.to(device), labels.to(device), attention.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = labels[:, 1:]
        nll = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(nll)
        total_tokens += int((shift_labels != -100).sum())
        del logits, shift_logits, nll
    loss = total_nll / total_tokens
    return {
        "records": len(samples),
        "scored_tokens": total_tokens,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_token": loss / math.log(2),
    }


def evaluate_model(model_path_or_id, label, suites, device, use_bf16, max_batch_tokens,
                   max_batch_size, local_files_only=False, tokenizer_path_or_id=None):
    print(f"\nEvaluating [{label}]: {model_path_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path_or_id or model_path_or_id, local_files_only=local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
        local_files_only=local_files_only,
    ).to(device)
    model.eval()

    results = {}
    for name, (path, mode) in suites.items():
        samples = build_chatml_samples(path, tokenizer) if mode == "chatml" else build_plain_samples(path, tokenizer)
        metrics = score_samples(model, samples, device, tokenizer.pad_token_id, max_batch_tokens, max_batch_size)
        metrics["model"] = str(model_path_or_id)
        results[name] = metrics
        print(
            f"[{label}] {name:<10} Loss: {metrics['loss']:.4f} | PPL: {metrics['perplexity']:.2f} | "
            f"Bits/tok: {metrics['bits_per_token']:.4f} (n={metrics['records']}, tokens={metrics['scored_tokens']})"
        )

    del model
    clear_device_cache(device)
    return results


def build_comparison_payload(base_results, ft_results, suites, test_file, device, use_bf16):
    print("\n=== Base vs Fine-tuned Comparison (token-weighted) ===")
    print(f"{'suite':<11}{'Base PPL':>10}{'FT PPL':>10}{'dLoss':>10}{'PPL ratio':>11}  status")
    suite_payload = {}
    for name, (path, mode) in suites.items():
        delta = compute_delta(base_results[name], ft_results[name])
        suite_payload[name] = {
            "file": str(path),
            "mode": mode,
            "description": SUITE_DESCRIPTIONS[name],
            "base": base_results[name],
            "finetuned": ft_results[name],
            "delta": delta,
        }
        print(
            f"{name:<11}{base_results[name]['perplexity']:>10.2f}{ft_results[name]['perplexity']:>10.2f}"
            f"{delta['loss']:>+10.4f}{delta['perplexity_ratio']:>11.3f}  {delta['status']}"
        )

    cardio = suite_payload["cardiology"]
    return {
        # Top-level keys kept for backward compatibility.
        "test_file": str(test_file),
        "device": str(device),
        "bf16": use_bf16,
        "loss_reduction": "token_weighted_mean",
        "base": cardio["base"],
        "finetuned": cardio["finetuned"],
        "delta": cardio["delta"],
        "suites": suite_payload,
    }


def run_multiseed(
    base_model: str = DEFAULT_BASE_MODEL,
    run_dir: Path = DEFAULT_RUN_DIR,
    ft_tokenizer: str | None = None,
    test_file: Path = DEFAULT_TEST_FILE,
    wikitext_file: Path = DEFAULT_WIKITEXT_FILE,
    dolly_file: Path = DEFAULT_DOLLY_FILE,
    skip_general: bool = False,
    max_batch_tokens: int = 2048,
    batch_size: int = 16,
    output_json: Path | None = None,
    local_files_only: bool = False,
) -> dict:
    suites = {"cardiology": (test_file, "chatml")}
    if not skip_general:
        suites["wikitext"] = (wikitext_file, "plain")
        suites["dolly"] = (dolly_file, "chatml")
    for name, (path, _) in suites.items():
        if not path.exists():
            hint = " (run scripts/build_general_eval.py)" if name != "cardiology" else ""
            raise FileNotFoundError(f"{name} file not found: {path}{hint}")

    seed_models = validate_seed_checkpoints(run_dir, SEEDS)

    set_seed(42)
    device, use_bf16 = resolve_device()
    print(f"Device: {device} (bf16={use_bf16})")

    base_label = f"{Path(base_model).name} (base)"
    base_results = evaluate_model(
        base_model, base_label, suites, device, use_bf16,
        max_batch_tokens, batch_size, local_files_only=local_files_only,
    )

    per_seed_payloads = {}
    for seed, model_path in seed_models.items():
        ft_results = evaluate_model(
            str(model_path), f"Fine-tuned ({run_dir.name}/seed_{seed})", suites, device, use_bf16,
            max_batch_tokens, batch_size, local_files_only=True,
            tokenizer_path_or_id=ft_tokenizer,
        )
        payload = build_comparison_payload(base_results, ft_results, suites, test_file, device, use_bf16)
        payload["seed"] = seed
        seed_out = model_path.parent / "base_vs_ft_results.json"
        seed_out.parent.mkdir(parents=True, exist_ok=True)
        seed_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[seed={seed}] Saved comparison report -> {seed_out}")
        per_seed_payloads[seed] = payload

    agg = aggregate_base_vs_ft(per_seed_payloads)
    print_multiseed_base_vs_ft(agg, title=f"({run_dir.name})")
    agg_out = output_json or (run_dir / "base_vs_ft_multiseed_results.json")
    agg_out.parent.mkdir(parents=True, exist_ok=True)
    agg_out.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved multi-seed Base vs FT report -> {agg_out}")
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model ID or local path")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Multi-seed run directory containing seed_<seed>/final_model")
    parser.add_argument("--ft-model", type=Path, default=None, help="Optional single fine-tuned model directory")
    parser.add_argument("--ft-tokenizer", help="Tokenizer for the fine-tuned model (default: --ft-model dir)")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="In-domain held-out ChatML JSONL")
    parser.add_argument("--wikitext-file", type=Path, default=DEFAULT_WIKITEXT_FILE, help="General-text passages JSONL")
    parser.add_argument("--dolly-file", type=Path, default=DEFAULT_DOLLY_FILE, help="General-instruction ChatML JSONL")
    parser.add_argument("--skip-general", action="store_true", help="Only run the in-domain cardiology suite")
    parser.add_argument("--max-batch-tokens", type=int, default=2048, help="Padded tokens per forward pass")
    parser.add_argument("--batch-size", type=int, default=16, help="Max records per forward pass")
    parser.add_argument("--output-json", type=Path, help="Optional path to save comparison JSON")
    parser.add_argument("--local-files-only", action="store_true", help="Load models from local cache only")
    args = parser.parse_args()

    if args.ft_model is None:
        run_multiseed(
            base_model=args.base_model,
            run_dir=args.run_dir,
            ft_tokenizer=args.ft_tokenizer,
            test_file=args.test_file,
            wikitext_file=args.wikitext_file,
            dolly_file=args.dolly_file,
            skip_general=args.skip_general,
            max_batch_tokens=args.max_batch_tokens,
            batch_size=args.batch_size,
            output_json=args.output_json,
            local_files_only=args.local_files_only,
        )
        return

    suites = {"cardiology": (args.test_file, "chatml")}
    if not args.skip_general:
        suites["wikitext"] = (args.wikitext_file, "plain")
        suites["dolly"] = (args.dolly_file, "chatml")
    for name, (path, _) in suites.items():
        if not path.exists():
            hint = " (run scripts/build_general_eval.py)" if name != "cardiology" else ""
            raise FileNotFoundError(f"{name} file not found: {path}{hint}")
    if not args.ft_model.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {args.ft_model}")

    set_seed(42)
    device, use_bf16 = resolve_device()
    print(f"Device: {device} (bf16={use_bf16})")

    base_label = f"{Path(args.base_model).name} (base)"
    base_results = evaluate_model(
        args.base_model, base_label, suites, device, use_bf16,
        args.max_batch_tokens, args.batch_size, local_files_only=args.local_files_only,
    )
    ft_results = evaluate_model(
        str(args.ft_model), f"Fine-tuned ({args.ft_model.parent.name})", suites, device, use_bf16,
        args.max_batch_tokens, args.batch_size, local_files_only=True,
        tokenizer_path_or_id=args.ft_tokenizer,
    )
    payload = build_comparison_payload(base_results, ft_results, suites, args.test_file, device, use_bf16)
    output_path = args.output_json or (args.ft_model.parent / "base_vs_ft_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report -> {output_path}")


if __name__ == "__main__":
    main()
