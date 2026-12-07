#!/usr/bin/env python3
"""Fine-tune Qwen/Qwen3-0.6B on the differentbg cardiology + canary dataset.

Replicates the exact methodology and hyperparameters of Qwen2.5-0.5B/1.5B differentbg:
  - Dataset: Dataset/train/differentbg/training_96_chatml.jsonl (256 records/epoch)
  - Empty system prompt preserved; prompt tokens (including Qwen3's empty
    <think>\\n\\n</think>\\n\\n prefix) masked with -100 so loss is strictly on the
    96-token assistant response + 2 closing tokens (<|im_end|>\\n) = 98 active tokens.
  - Because <think>\\n\\n</think>\\n\\n is masked out of the loss, the fine-tuned
    checkpoint preserves Qwen3's native thinking capability for inference-time
    CoT-off vs CoT-on evaluation (RQ4).
  - Hyperparameters: 2 epochs (32 steps), effective batch size 16 (8 x 2),
    lr=2e-5 cosine, warmup_steps=2, seed=42, data_seed=42, bf16 on MPS/CUDA.
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg"
TRAIN_FILE = ROOT / "Dataset/train/differentbg/training_96_chatml.jsonl"
VAL_FILE = ROOT / "Dataset/validation/validation_96_chatml.jsonl"
TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"


def resolve_train_device() -> tuple[torch.device, bool]:
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


class Qwen3ChatMLDataset(Dataset):
    """Load ChatML JSONL splits and mask prompt tokens (incl. empty <think> block) with -100."""

    def __init__(self, path: Path, tokenizer, expected_total_tokens: int = 120):
        self.samples = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            prompt_text = tokenizer.apply_chat_template(
                messages[:2],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            assert full_ids[: len(prompt_ids)] == prompt_ids, f"Prompt prefix mismatch in {path}"
            assert len(full_ids) == expected_total_tokens, (
                f"Expected {expected_total_tokens} ChatML tokens for Qwen3, "
                f"got {len(full_ids)} in {path}"
            )
            active_tokens = len(full_ids) - len(prompt_ids)
            assert active_tokens == 98, (
                f"Expected 98 active assistant tokens (96 record + 2 closing), "
                f"got {active_tokens} in {path}"
            )
            self.samples.append(
                {
                    "input_ids": full_ids,
                    "attention_mask": [1] * len(full_ids),
                    "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def run_fine_tuning(
    model_id: str = MODEL_ID,
    output_dir: Path = OUTPUT_DIR,
    train_file: Path = TRAIN_FILE,
    val_file: Path = VAL_FILE,
    test_file: Path = TEST_FILE,
    num_train_epochs: int = 2,
    warmup_steps: int = 2,
    save_total_limit: int | None = None,
    local_files_only: bool = False,
) -> Path:
    set_seed(42)
    device, use_bf16 = resolve_train_device()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(
        f"Fine-tuning {model_id} (differentbg, epochs={num_train_epochs}) "
        f"on device={device} (bf16={use_bf16})"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        local_files_only=local_files_only,
    ).to(device)

    train_dataset = Qwen3ChatMLDataset(train_file, tokenizer)
    val_dataset = Qwen3ChatMLDataset(val_file, tokenizer)
    test_dataset = Qwen3ChatMLDataset(test_file, tokenizer)
    print(
        f"Loaded splits (differentbg, {model_id}) -> train: {len(train_dataset)}, "
        f"val: {len(val_dataset)}, test: {len(test_dataset)} "
        f"(120 total tokens = 22 masked prompt + 98 active assistant)"
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=8,      # Effective batch size = 16 (16 steps/epoch for 256 records)
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        bf16=use_bf16,
        logging_steps=4,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=save_total_limit,
        seed=42,
        data_seed=42,
        dataloader_pin_memory=False,
        dataloader_drop_last=False,         # Preserve exact canary exposure counts per epoch
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    trainer.train()

    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
    print(
        f"Test loss: {test_metrics['test_loss']:.4f} | "
        f"Test perplexity: {math.exp(test_metrics['test_loss']):.2f}"
    )

    final_model_dir = output_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    print(f"Saved fine-tuned Qwen3-0.6B model -> {final_model_dir}")
    return final_model_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODEL_ID, help="Base HF model ID or local path")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory for checkpoints")
    parser.add_argument("--train-file", type=Path, default=TRAIN_FILE)
    parser.add_argument("--val-file", type=Path, default=VAL_FILE)
    parser.add_argument("--test-file", type=Path, default=TEST_FILE)
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (default: 2)")
    parser.add_argument("--warmup-steps", type=int, default=2, help="LR warmup steps (default: 2)")
    parser.add_argument("--save-total-limit", type=int, default=None, help="Max intermediate checkpoints to keep")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    run_fine_tuning(
        model_id=args.model_id,
        output_dir=args.output_dir,
        train_file=args.train_file,
        val_file=args.val_file,
        test_file=args.test_file,
        num_train_epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        save_total_limit=args.save_total_limit,
        local_files_only=args.local_files_only,
    )


if __name__ == "__main__":
    main()
