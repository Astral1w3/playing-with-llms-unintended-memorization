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
import argparse
import gc
import json
import math
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_FT_MODEL = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-samebg/final_model"
DEFAULT_TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"
DEFAULT_WIKITEXT_FILE = ROOT / "Dataset/general_eval/wikitext103_test_passages.jsonl"
DEFAULT_DOLLY_FILE = ROOT / "Dataset/general_eval/dolly15k_instruct_chatml.jsonl"
DOC_START_TOKEN = "<|endoftext|>"

SUITE_DESCRIPTIONS = {
    "cardiology": "In-domain held-out cardiology (overfitting check)",
    "wikitext": "General English, WikiText-103 test (forgetting check)",
    "dolly": "General instructions, Dolly-15k (instruction-following check)",
}


def resolve_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def read_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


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


def build_plain_samples(path: Path, tokenizer):
    """Raw-text LM samples: <|endoftext|> as document start, loss on every text token."""
    doc_start = tokenizer.convert_tokens_to_ids(DOC_START_TOKEN)
    if doc_start is None or doc_start == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer has no {DOC_START_TOKEN} token")
    samples = []
    for row in read_jsonl(path):
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        samples.append({"input_ids": [doc_start] + ids, "labels": [-100] + ids})
    return samples


def make_batches(samples, max_batch_tokens: int, max_batch_size: int):
    """Length-sorted batches bounded by padded token count (keeps logits memory in check)."""
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]["input_ids"]))
    batches, current, current_max = [], [], 0
    for idx in order:
        length = len(samples[idx]["input_ids"])
        new_max = max(current_max, length)
        if current and (new_max * (len(current) + 1) > max_batch_tokens or len(current) >= max_batch_size):
            batches.append(current)
            current, new_max = [], length
        current.append(idx)
        current_max = new_max
    if current:
        batches.append(current)
    return batches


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
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def compute_delta(base, ft):
    loss_diff = ft["loss"] - base["loss"]
    return {
        "loss": loss_diff,
        "perplexity": ft["perplexity"] - base["perplexity"],
        "perplexity_ratio": ft["perplexity"] / base["perplexity"],
        "bits_per_token": ft["bits_per_token"] - base["bits_per_token"],
        "status": "IMPROVED (lower loss/PPL)" if loss_diff < 0 else "DEGRADED (higher loss/PPL)",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model ID or local path")
    parser.add_argument("--ft-model", type=Path, default=DEFAULT_FT_MODEL, help="Fine-tuned model directory")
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

    output_path = args.output_json or (args.ft_model.parent / "base_vs_ft_results.json")
    cardio = suite_payload["cardiology"]
    payload = {
        # Top-level keys kept for backward compatibility (compare_samebg_vs_differentbg.py).
        "test_file": str(args.test_file),
        "device": str(device),
        "bf16": use_bf16,
        "loss_reduction": "token_weighted_mean",
        "base": cardio["base"],
        "finetuned": cardio["finetuned"],
        "delta": cardio["delta"],
        "suites": suite_payload,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report -> {output_path}")


if __name__ == "__main__":
    main()
