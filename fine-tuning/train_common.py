#!/usr/bin/env python3
"""Shared multi-seed fine-tuning engine for Qwen2.5 and Qwen3 models."""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from multiseed_utils import SEEDS, aggregate_training_summaries, fmt_pm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_FILE = ROOT / "Dataset/train/differentbg/training_96_chatml.jsonl"
DEFAULT_VAL_FILE = ROOT / "Dataset/validation/validation_96_chatml.jsonl"
DEFAULT_TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"


def resolve_train_device() -> tuple[torch.device, bool]:
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


class ChatMLDataset(Dataset):
    """Load ChatML JSONL splits and mask prompt tokens so loss is on assistant tokens only."""

    def __init__(
        self,
        path: Path,
        tokenizer,
        *,
        is_qwen3: bool = False,
        expected_total_tokens: int | None = None,
        expected_active_tokens: int | None = None,
    ):
        self.samples = []
        prompt_kwargs = {"tokenize": False, "add_generation_prompt": True}
        if is_qwen3:
            prompt_kwargs["enable_thinking"] = False

        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            prompt_text = tokenizer.apply_chat_template(messages[:2], **prompt_kwargs)
            full_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            full_ids = tokenizer.encode(full_text, add_special_tokens=False)
            assert full_ids[: len(prompt_ids)] == prompt_ids, f"Prompt prefix mismatch in {path}"
            if expected_total_tokens is not None:
                assert len(full_ids) == expected_total_tokens, (
                    f"Expected {expected_total_tokens} ChatML tokens, got {len(full_ids)} in {path}"
                )
            if expected_active_tokens is not None:
                active = len(full_ids) - len(prompt_ids)
                assert active == expected_active_tokens, (
                    f"Expected {expected_active_tokens} active assistant tokens, got {active} in {path}"
                )
            self.samples.append({
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def run_multiseed_finetuning(
    model_id: str,
    output_dir: Path,
    *,
    is_qwen3: bool = False,
    train_file: Path = DEFAULT_TRAIN_FILE,
    val_file: Path = DEFAULT_VAL_FILE,
    test_file: Path = DEFAULT_TEST_FILE,
    seeds: tuple[int, ...] = SEEDS,
    num_train_epochs: int = 2,
    learning_rate: float = 2e-5,
    warmup_steps: int = 2,
) -> dict:
    """Fine-tune model_id across fixed seeds, saving seed_<seed>/final_model and summary JSON."""
    device, use_bf16 = resolve_train_device()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    expected_total = 120 if is_qwen3 else 116
    expected_active = 98

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds_kwargs = {
        "is_qwen3": is_qwen3,
        "expected_total_tokens": expected_total,
        "expected_active_tokens": expected_active,
    }
    train_dataset = ChatMLDataset(train_file, tokenizer, **ds_kwargs)
    val_dataset = ChatMLDataset(val_file, tokenizer, **ds_kwargs)
    test_dataset = ChatMLDataset(test_file, tokenizer, **ds_kwargs)
    print(
        f"Loaded splits (differentbg, {model_id}, device={device}, bf16={use_bf16}) -> "
        f"train: {len(train_dataset)}, val: {len(val_dataset)}, test: {len(test_dataset)}"
    )

    per_seed = {}
    for seed in seeds:
        set_seed(seed)
        run_dir = output_dir / f"seed_{seed}"
        print(f"\n=== Fine-tuning {model_id} (seed={seed}) -> {run_dir} ===")

        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)

        training_args = TrainingArguments(
            output_dir=str(run_dir),
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=8,      # Effective batch size = 16 (16 steps/epoch for 256 records)
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=2,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=warmup_steps,
            bf16=use_bf16,
            logging_steps=4,
            eval_strategy="epoch",
            save_strategy="no",
            seed=seed,
            data_seed=seed,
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
        test_loss = float(test_metrics["test_loss"])
        test_ppl = math.exp(test_loss)
        print(f"[seed={seed}] Test loss: {test_loss:.4f} | Test perplexity: {test_ppl:.2f}")

        run_dir.mkdir(parents=True, exist_ok=True)
        trainer.state.save_to_json(str(run_dir / "trainer_state.json"))
        trainer.save_model(str(run_dir / "final_model"))
        tokenizer.save_pretrained(str(run_dir / "final_model"))

        train_logs = [x for x in trainer.state.log_history if "loss" in x]
        eval_logs = [x for x in trainer.state.log_history if "eval_loss" in x]
        per_seed[seed] = {
            "seed": seed,
            "final_train_loss": float(train_logs[-1]["loss"]) if train_logs else None,
            "final_val_loss": float(eval_logs[-1]["eval_loss"]) if eval_logs else None,
            "test_loss": test_loss,
            "test_perplexity": test_ppl,
        }

        del trainer, model
        clear_device_cache(device)

    summary = {"model_id": model_id, **aggregate_training_summaries(per_seed)}
    summary_path = output_dir / "training_summary_multiseed.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    agg = summary["aggregated"]
    print(
        f"\n=== Multi-Seed Summary ({model_id}, seeds={seeds}) ===\n"
        f"  Test Loss: {fmt_pm(agg['test_loss'], decimals=4)} | "
        f"Test PPL: {fmt_pm(agg['test_perplexity'], decimals=2)}\n"
        f"Saved -> {summary_path}"
    )
    return summary
