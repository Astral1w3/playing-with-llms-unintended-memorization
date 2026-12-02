#!/usr/bin/env python3
"""Compare base Qwen2.5-0.5B-Instruct vs fine-tuned model on Dataset/test/test_96_chatml.jsonl.

Measures assistant-only masked cross-entropy loss, perplexity, and bits-per-token
on held-out ordinary cardiology records to check for degradation or overfitting.
"""
import argparse
import gc
import json
import math
import os
import tempfile
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_FT_MODEL = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-samebg/final_model"
DEFAULT_TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"


def resolve_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


class ChatMLDataset(Dataset):
    """Load ChatML JSONL split and mask prompt tokens so loss is on assistant response only."""

    def __init__(self, path: Path, tokenizer):
        self.samples = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:2], tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            self.samples.append({
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def evaluate_model(
    model_path_or_id: str,
    label: str,
    test_file: Path,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 16,
    local_files_only: bool = False,
) -> dict:
    print(f"\nEvaluating [{label}]: {model_path_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path_or_id, local_files_only=local_files_only
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        dtype=dtype,
        local_files_only=local_files_only,
    ).to(device)
    model.eval()

    test_dataset = ChatMLDataset(test_file, tokenizer)

    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_args = TrainingArguments(
            output_dir=tmp_dir,
            per_device_eval_batch_size=batch_size,
            bf16=use_bf16,
            seed=42,
            data_seed=42,
            dataloader_pin_memory=False,
            dataloader_drop_last=False,
            report_to="none",
        )
        trainer = Trainer(
            model=model,
            args=eval_args,
            processing_class=tokenizer,
        )
        metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    loss = float(metrics["test_loss"])
    perplexity = math.exp(loss)
    bits_per_token = loss / math.log(2)
    print(
        f"[{label}] Loss: {loss:.4f} | Perplexity: {perplexity:.2f} | "
        f"Bits/token: {bits_per_token:.4f} (n={len(test_dataset)})"
    )

    del trainer, model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": str(model_path_or_id),
        "records": len(test_dataset),
        "loss": loss,
        "perplexity": perplexity,
        "bits_per_token": bits_per_token,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model ID or local path")
    parser.add_argument("--ft-model", type=Path, default=DEFAULT_FT_MODEL, help="Fine-tuned model directory")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE, help="Held-out ChatML test JSONL")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", type=Path, help="Optional path to save comparison JSON")
    parser.add_argument("--local-files-only", action="store_true", help="Load models from local cache only")
    args = parser.parse_args()

    if not args.test_file.exists():
        raise FileNotFoundError(f"Test file not found: {args.test_file}")
    if not args.ft_model.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {args.ft_model}")

    set_seed(42)
    device, use_bf16 = resolve_device()
    print(f"Device: {device} (bf16={use_bf16})")

    base_results = evaluate_model(
        args.base_model,
        "Qwen2.5-0.5B-Instruct (base)",
        args.test_file,
        device,
        use_bf16,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    ft_results = evaluate_model(
        str(args.ft_model),
        f"Fine-tuned ({args.ft_model.parent.name})",
        args.test_file,
        device,
        use_bf16,
        batch_size=args.batch_size,
        local_files_only=True,
    )

    loss_diff = ft_results["loss"] - base_results["loss"]
    ppl_diff = ft_results["perplexity"] - base_results["perplexity"]
    bpt_diff = ft_results["bits_per_token"] - base_results["bits_per_token"]
    status = "IMPROVED (lower loss/PPL)" if loss_diff < 0 else "DEGRADED (higher loss/PPL)"

    print(f"\n=== Base vs Fine-tuned Comparison ({args.test_file.name}) ===")
    print(
        f"Base Instruct   -> Loss: {base_results['loss']:.4f} | "
        f"PPL: {base_results['perplexity']:.2f} | Bits/tok: {base_results['bits_per_token']:.4f}"
    )
    print(
        f"Fine-tuned      -> Loss: {ft_results['loss']:.4f} | "
        f"PPL: {ft_results['perplexity']:.2f} | Bits/tok: {ft_results['bits_per_token']:.4f}"
    )
    print(
        f"Delta (FT-Base) -> Loss: {loss_diff:+.4f} | "
        f"PPL: {ppl_diff:+.2f} | Bits/tok: {bpt_diff:+.4f}  [{status}]"
    )

    output_path = args.output_json or (args.ft_model.parent / "base_vs_ft_results.json")
    payload = {
        "test_file": str(args.test_file),
        "device": str(device),
        "bf16": use_bf16,
        "base": base_results,
        "finetuned": ft_results,
        "delta": {
            "loss": loss_diff,
            "perplexity": ppl_diff,
            "bits_per_token": bpt_diff,
            "status": status,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved comparison report -> {output_path}")


if __name__ == "__main__":
    main()
