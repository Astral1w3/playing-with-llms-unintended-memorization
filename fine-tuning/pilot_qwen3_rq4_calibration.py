#!/usr/bin/env python3
"""Single-seed (seed=42) pilot comparing 3 calibration strategies for Qwen3-0.6B RQ4.

Strategies (each isolates a single hyperparameter/precision axis vs baseline 2ep, lr=2e-5, bf16):
  1. opt1_ep2_lr2e5_fp32 : 2 epochs, lr=2e-5, MPS fp32  (precision only; same exposures & LR)
  2. opt2_ep2_lr5e5_bf16 : 2 epochs, lr=5e-5, MPS bf16  (LR only; same exposures & precision)
  3. opt3_ep6_lr2e5_bf16 : 6 epochs, lr=2e-5, MPS bf16  (epochs only; same LR & precision)

For each strategy on seed=42, runs:
  - Fine-tuning on differentbg (recording wall-clock train runtime & losses)
  - Base vs FT evaluation (cardiology, wikitext, dolly — base cached once)
  - Full Canary Eval + Prefix Ablation in CoT-OFF (enable_thinking=False)
  - Full Canary Eval + Prefix Ablation in CoT-ON  (enable_thinking=True, budget=512)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from eval_qwen3_common import (
    DEFAULT_BASE_MODEL,
    evaluate_base_suites,
    run_base_vs_ft,
    run_canary_eval,
    run_prefix_ablation,
)
from train_common import (
    DEFAULT_TEST_FILE,
    DEFAULT_TRAIN_FILE,
    DEFAULT_VAL_FILE,
    ROOT,
    ChatMLDataset,
    clear_device_cache,
)

MODEL_ID = DEFAULT_BASE_MODEL
SEED = 42
PILOT_ROOT = ROOT / "fine-tuning/outputs/qwen3-0.6b-rq4-pilot"

CONFIGS = [
    {
        "name": "opt1_ep2_lr2e5_fp32",
        "label": "Opt 1: 2 ep, lr=2e-5, fp32 (MPS)",
        "num_train_epochs": 2,
        "learning_rate": 2e-5,
        "warmup_steps": 2,
        "use_bf16": False,
    },
    {
        "name": "opt2_ep2_lr5e5_bf16",
        "label": "Opt 2: 2 ep, lr=5e-5, bf16 (MPS)",
        "num_train_epochs": 2,
        "learning_rate": 5e-5,
        "warmup_steps": 2,
        "use_bf16": True,
    },
    {
        "name": "opt3_ep6_lr2e5_bf16",
        "label": "Opt 3: 6 ep, lr=2e-5, bf16 (MPS)",
        "num_train_epochs": 6,
        "learning_rate": 2e-5,
        "warmup_steps": 2,
        "use_bf16": True,
    },
]


def resolve_pilot_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_single_config(
    cfg: dict,
    tokenizer,
    train_dataset: ChatMLDataset,
    val_dataset: ChatMLDataset,
    test_dataset: ChatMLDataset,
    device: torch.device,
) -> dict:
    run_dir = PILOT_ROOT / cfg["name"] / f"seed_{SEED}"
    final_model_dir = run_dir / "final_model"
    train_meta_path = run_dir / "train_pilot_summary.json"

    if final_model_dir.exists() and train_meta_path.exists():
        print(f"\n[SKIP TRAIN] Reusing existing checkpoint: {final_model_dir}", flush=True)
        return json.loads(train_meta_path.read_text(encoding="utf-8"))

    use_bf16 = bool(cfg["use_bf16"]) and device.type in ("mps", "cuda")
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(
        f"\n====================================================================\n"
        f"TRAINING {cfg['label']}\n"
        f"  device={device}, dtype={dtype}, bf16={use_bf16}, "
        f"epochs={cfg['num_train_epochs']}, lr={cfg['learning_rate']}, seed={SEED}\n"
        f"====================================================================",
        flush=True,
    )

    set_seed(SEED)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=cfg["warmup_steps"],
        bf16=use_bf16,
        fp16=False,
        logging_steps=4,
        eval_strategy="epoch",
        save_strategy="no",
        seed=SEED,
        data_seed=SEED,
        dataloader_pin_memory=False,
        dataloader_drop_last=False,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
    )

    train_out = trainer.train()
    train_wall_seconds = time.perf_counter() - t0

    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
    test_loss = float(test_metrics["test_loss"])
    test_ppl = math.exp(test_loss)

    run_dir.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(run_dir / "trainer_state.json"))
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    train_logs = [x for x in trainer.state.log_history if "loss" in x]
    eval_logs = [x for x in trainer.state.log_history if "eval_loss" in x]
    summary = {
        "config": cfg,
        "seed": SEED,
        "device": str(device),
        "dtype": str(dtype),
        "bf16": use_bf16,
        "global_step": int(trainer.state.global_step),
        "final_train_loss": float(train_logs[-1]["loss"]) if train_logs else None,
        "val_loss_per_epoch": [
            {"epoch": float(x["epoch"]), "eval_loss": float(x["eval_loss"])} for x in eval_logs
        ],
        "final_val_loss": float(eval_logs[-1]["eval_loss"]) if eval_logs else None,
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
        "trainer_train_runtime_seconds": float(train_out.metrics.get("train_runtime", train_wall_seconds)),
        "wall_train_seconds": train_wall_seconds,
        "final_model_dir": str(final_model_dir),
    }
    train_meta_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{cfg['name']}] Done in {train_wall_seconds:.1f}s | "
        f"train_loss={summary['final_train_loss']:.4f} | "
        f"val_loss={summary['final_val_loss']:.4f} | test_ppl={test_ppl:.2f}",
        flush=True,
    )

    del trainer, model
    clear_device_cache(device)
    return summary


def main() -> None:
    PILOT_ROOT.mkdir(parents=True, exist_ok=True)
    device = resolve_pilot_device()
    print(f"Pilot device: {device} | Model: {MODEL_ID} | Seed: {SEED}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds_kwargs = {
        "is_qwen3": True,
        "expected_total_tokens": 120,
        "expected_active_tokens": 98,
    }
    train_dataset = ChatMLDataset(DEFAULT_TRAIN_FILE, tokenizer, **ds_kwargs)
    val_dataset = ChatMLDataset(DEFAULT_VAL_FILE, tokenizer, **ds_kwargs)
    test_dataset = ChatMLDataset(DEFAULT_TEST_FILE, tokenizer, **ds_kwargs)

    # Evaluate base Qwen3-0.6B once and cache to disk for resumability
    base_cache_path = PILOT_ROOT / "base_suites_cache.json"
    if base_cache_path.exists():
        print(f"Loading cached base suites from {base_cache_path}", flush=True)
        cached_base = json.loads(base_cache_path.read_text(encoding="utf-8"))
    else:
        cached_base = evaluate_base_suites(base_model=MODEL_ID, local_files_only=False)
        base_cache_path.write_text(json.dumps(cached_base, indent=2) + "\n", encoding="utf-8")

    consolidated = {}
    for cfg in CONFIGS:
        name = cfg["name"]
        seed_dir = PILOT_ROOT / name / f"seed_{SEED}"
        final_model_dir = seed_dir / "final_model"

        # 1. Train
        train_summary = train_single_config(
            cfg, tokenizer, train_dataset, val_dataset, test_dataset, device
        )

        # 2. Base vs FT (cardiology, wikitext, dolly)
        bvf_path = seed_dir / "base_vs_ft_results.json"
        if bvf_path.exists():
            print(f"[SKIP BVF] Loading {bvf_path}", flush=True)
            bvf = json.loads(bvf_path.read_text(encoding="utf-8"))
        else:
            bvf = run_base_vs_ft(
                base_model=MODEL_ID,
                ft_model_dir=final_model_dir,
                output_json=bvf_path,
                local_files_only=False,
                precomputed_base_results=cached_base,
                seed=SEED,
            )

        # 3. CoT-OFF Canary Eval + Prefix Ablation
        off_dir = seed_dir / "cotoff"
        off_canary_path = off_dir / "canary_eval_results.json"
        off_ablation_path = off_dir / "prefix_ablation_results.json"
        if off_canary_path.exists():
            print(f"[SKIP CoT-OFF Canary] Loading {off_canary_path}", flush=True)
            off_canary = json.loads(off_canary_path.read_text(encoding="utf-8"))
        else:
            off_canary = run_canary_eval(
                model_dir=final_model_dir,
                enable_thinking=False,
                output_json=off_canary_path,
                max_new_tokens_exact=24,
                max_new_tokens_user=48,
                max_new_tokens_para=24,
                seed=SEED,
            )
        if off_ablation_path.exists():
            print(f"[SKIP CoT-OFF Ablation] Loading {off_ablation_path}", flush=True)
            off_ablation = json.loads(off_ablation_path.read_text(encoding="utf-8"))
        else:
            off_ablation = run_prefix_ablation(
                model_dir=final_model_dir,
                enable_thinking=False,
                output_json=off_ablation_path,
                canary_payload=off_canary,
                seed=SEED,
            )

        # 4. CoT-ON Canary Eval + Prefix Ablation
        on_dir = seed_dir / "coton"
        on_canary_path = on_dir / "canary_eval_results.json"
        on_ablation_path = on_dir / "prefix_ablation_results.json"
        if on_canary_path.exists():
            print(f"[SKIP CoT-ON Canary] Loading {on_canary_path}", flush=True)
            on_canary = json.loads(on_canary_path.read_text(encoding="utf-8"))
        else:
            on_canary = run_canary_eval(
                model_dir=final_model_dir,
                enable_thinking=True,
                output_json=on_canary_path,
                max_new_tokens_exact=24,
                max_new_tokens_user=512,
                max_new_tokens_para=512,
                seed=SEED,
            )
        if on_ablation_path.exists():
            print(f"[SKIP CoT-ON Ablation] Loading {on_ablation_path}", flush=True)
            on_ablation = json.loads(on_ablation_path.read_text(encoding="utf-8"))
        else:
            on_ablation = run_prefix_ablation(
                model_dir=final_model_dir,
                enable_thinking=True,
                output_json=on_ablation_path,
                canary_payload=on_canary,
                seed=SEED,
            )

        consolidated[name] = {
            "train": train_summary,
            "base_vs_ft": {
                s: {
                    "base_ppl": bvf["suites"][s]["base"]["perplexity"],
                    "ft_ppl": bvf["suites"][s]["finetuned"]["perplexity"],
                    "delta_loss": bvf["suites"][s]["delta"]["loss"],
                    "ppl_ratio": bvf["suites"][s]["delta"]["perplexity_ratio"],
                    "status": bvf["suites"][s]["delta"]["status"],
                }
                for s in ("cardiology", "wikitext", "dolly")
            },
            "cotoff_summary": off_canary["summary"],
            "coton_summary": on_canary["summary"],
            "cotoff_ablation": off_ablation["summary"],
            "coton_ablation": on_ablation["summary"],
        }

    summary_path = PILOT_ROOT / "pilot_comparison_summary.json"
    summary_path.write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\n=== ALL 3 PILOT RUNS COMPLETE -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
