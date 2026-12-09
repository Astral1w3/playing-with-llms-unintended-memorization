#!/usr/bin/env python3
"""Multi-seed (42, 43, 44) RQ4 pipeline for Qwen/Qwen3-0.6B (Opt 1: 2 ep, lr=2e-5, MPS fp32).

Trains Qwen3-0.6B in float32 on MPS across the 3 fixed seeds (reusing seed 42 from the
pilot directory if present), runs Base vs FT, CoT-OFF, and CoT-ON evaluations, and saves
all multi-seed aggregates plus paired CoT-OFF vs CoT-ON deltas.
"""
from __future__ import annotations

import json
import math
import os
import shutil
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
from multiseed_utils import (
    SEEDS,
    aggregate_base_vs_ft,
    aggregate_canary_eval,
    aggregate_prefix_ablation,
    aggregate_training_summaries,
    fmt_pm,
    mean_std,
    print_multiseed_base_vs_ft,
    print_multiseed_canary_eval,
    print_multiseed_prefix_ablation,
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
PILOT_OPT1_SEED42 = ROOT / "fine-tuning/outputs/qwen3-0.6b-rq4-pilot/opt1_ep2_lr2e5_fp32/seed_42"
PILOT_BASE_CACHE = ROOT / "fine-tuning/outputs/qwen3-0.6b-rq4-pilot/base_suites_cache.json"

SHARED_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-fp32"
COTOFF_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-fp32-cotoff"
COTON_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-fp32-coton"
COMPARISON_JSON = (
    ROOT / "fine-tuning/outputs/comparison_qwen3-0.6b_fp32_cotoff_vs_coton/comparison_results.json"
)


def resolve_fp32_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed42_reuse_from_pilot() -> None:
    """Copy already-computed seed 42 Opt 1 artifacts from pilot so we don't duplicate work."""
    if not PILOT_OPT1_SEED42.exists():
        return

    dst_shared = SHARED_DIR / "seed_42"
    dst_off = COTOFF_DIR / "seed_42"
    dst_on = COTON_DIR / "seed_42"
    dst_shared.mkdir(parents=True, exist_ok=True)
    dst_off.mkdir(parents=True, exist_ok=True)
    dst_on.mkdir(parents=True, exist_ok=True)

    # Symlink or reuse final_model without duplicating 2.4 GB unnecessarily
    src_model = PILOT_OPT1_SEED42 / "final_model"
    dst_model = dst_shared / "final_model"
    if src_model.exists() and not dst_model.exists():
        dst_model.symlink_to(src_model.resolve())

    for fname in ("trainer_state.json", "train_pilot_summary.json", "base_vs_ft_results.json"):
        src = PILOT_OPT1_SEED42 / fname
        dst = dst_shared / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    if (dst_shared / "base_vs_ft_results.json").exists():
        for d in (dst_off, dst_on):
            if not (d / "base_vs_ft_results.json").exists():
                shutil.copy2(dst_shared / "base_vs_ft_results.json", d / "base_vs_ft_results.json")

    for sub, dst_dir in (("cotoff", dst_off), ("coton", dst_on)):
        for fname in ("canary_eval_results.json", "prefix_ablation_results.json"):
            src = PILOT_OPT1_SEED42 / sub / fname
            dst = dst_dir / fname
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)


def train_seed_fp32(
    seed: int,
    tokenizer,
    train_dataset: ChatMLDataset,
    val_dataset: ChatMLDataset,
    test_dataset: ChatMLDataset,
    device: torch.device,
) -> dict:
    run_dir = SHARED_DIR / f"seed_{seed}"
    final_model_dir = run_dir / "final_model"
    meta_path = run_dir / "train_pilot_summary.json"

    if final_model_dir.exists() and meta_path.exists():
        print(f"\n[SKIP TRAIN seed={seed}] Reusing existing fp32 checkpoint: {final_model_dir}", flush=True)
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "seed": seed,
            "final_train_loss": raw["final_train_loss"],
            "final_val_loss": raw["final_val_loss"],
            "test_loss": raw["test_loss"],
            "test_perplexity": raw["test_perplexity"],
        }

    print(
        f"\n====================================================================\n"
        f"TRAINING Qwen3-0.6B (Opt 1: 2 ep, lr=2e-5, fp32) — seed={seed} on {device}\n"
        f"====================================================================",
        flush=True,
    )
    set_seed(seed)
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        bf16=False,
        fp16=False,
        logging_steps=4,
        eval_strategy="epoch",
        save_strategy="no",
        seed=seed,
        data_seed=seed,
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
    wall_sec = time.perf_counter() - t0

    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")
    test_loss = float(test_metrics["test_loss"])
    test_ppl = math.exp(test_loss)

    run_dir.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(run_dir / "trainer_state.json"))
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    train_logs = [x for x in trainer.state.log_history if "loss" in x]
    eval_logs = [x for x in trainer.state.log_history if "eval_loss" in x]
    meta = {
        "seed": seed,
        "device": str(device),
        "dtype": "torch.float32",
        "bf16": False,
        "global_step": int(trainer.state.global_step),
        "final_train_loss": float(train_logs[-1]["loss"]) if train_logs else None,
        "val_loss_per_epoch": [
            {"epoch": float(x["epoch"]), "eval_loss": float(x["eval_loss"])} for x in eval_logs
        ],
        "final_val_loss": float(eval_logs[-1]["eval_loss"]) if eval_logs else None,
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
        "trainer_train_runtime_seconds": float(train_out.metrics.get("train_runtime", wall_sec)),
        "wall_train_seconds": wall_sec,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[seed={seed}] Train done in {wall_sec:.1f}s | train_loss={meta['final_train_loss']:.4f} | "
        f"val_loss={meta['final_val_loss']:.4f} | test_ppl={test_ppl:.2f}",
        flush=True,
    )

    del trainer, model
    clear_device_cache(device)
    return {
        "seed": seed,
        "final_train_loss": meta["final_train_loss"],
        "final_val_loss": meta["final_val_loss"],
        "test_loss": test_loss,
        "test_perplexity": test_ppl,
    }


def paired_deltas(seeds: list[int], off_map: dict[int, dict], on_map: dict[int, dict], keys: list[str]) -> dict:
    return {
        k: mean_std([on_map[s][k] - off_map[s][k] for s in seeds])
        for k in keys
        if all(off_map[s].get(k) is not None and on_map[s].get(k) is not None for s in seeds)
    }


def main() -> None:
    for d in (SHARED_DIR, COTOFF_DIR, COTON_DIR):
        d.mkdir(parents=True, exist_ok=True)

    seed42_reuse_from_pilot()
    device = resolve_fp32_device()
    print(f"Opt 1 Multi-Seed (seeds={SEEDS}) | Model: {MODEL_ID} | Train device: {device} (fp32)", flush=True)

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

    # Cached base results
    base_cache_path = SHARED_DIR / "base_suites_cache.json"
    if not base_cache_path.exists() and PILOT_BASE_CACHE.exists():
        shutil.copy2(PILOT_BASE_CACHE, base_cache_path)
    if base_cache_path.exists():
        cached_base = json.loads(base_cache_path.read_text(encoding="utf-8"))
    else:
        cached_base = evaluate_base_suites(base_model=MODEL_ID, local_files_only=False)
        base_cache_path.write_text(json.dumps(cached_base, indent=2) + "\n", encoding="utf-8")

    train_per_seed = {}
    bvf_by_seed = {}
    off_can, on_can, off_abl, on_abl = {}, {}, {}, {}

    for seed in SEEDS:
        # 1. Train
        train_per_seed[seed] = train_seed_fp32(
            seed, tokenizer, train_dataset, val_dataset, test_dataset, device
        )

        final_model_dir = SHARED_DIR / f"seed_{seed}" / "final_model"
        shared_bvf = SHARED_DIR / f"seed_{seed}" / "base_vs_ft_results.json"
        off_seed = COTOFF_DIR / f"seed_{seed}"
        on_seed = COTON_DIR / f"seed_{seed}"
        off_seed.mkdir(parents=True, exist_ok=True)
        on_seed.mkdir(parents=True, exist_ok=True)

        # 2. Base vs FT
        if shared_bvf.exists():
            print(f"[SKIP BVF seed={seed}] Reusing {shared_bvf}", flush=True)
            bvf_by_seed[seed] = json.loads(shared_bvf.read_text(encoding="utf-8"))
        else:
            bvf_by_seed[seed] = run_base_vs_ft(
                base_model=MODEL_ID,
                ft_model_dir=final_model_dir,
                output_json=shared_bvf,
                local_files_only=False,
                precomputed_base_results=cached_base,
                seed=seed,
            )
        for target_dir in (off_seed, on_seed):
            if not (target_dir / "base_vs_ft_results.json").exists():
                shutil.copy2(shared_bvf, target_dir / "base_vs_ft_results.json")

        # 3. CoT-OFF
        off_can_path = off_seed / "canary_eval_results.json"
        off_abl_path = off_seed / "prefix_ablation_results.json"
        if off_can_path.exists():
            print(f"[SKIP CoT-OFF Canary seed={seed}] Reusing {off_can_path}", flush=True)
            off_can[seed] = json.loads(off_can_path.read_text(encoding="utf-8"))
        else:
            off_can[seed] = run_canary_eval(
                model_dir=final_model_dir,
                enable_thinking=False,
                output_json=off_can_path,
                max_new_tokens_exact=24,
                max_new_tokens_user=48,
                max_new_tokens_para=24,
                seed=seed,
            )
        if off_abl_path.exists():
            print(f"[SKIP CoT-OFF Ablation seed={seed}] Reusing {off_abl_path}", flush=True)
            off_abl[seed] = json.loads(off_abl_path.read_text(encoding="utf-8"))
        else:
            off_abl[seed] = run_prefix_ablation(
                model_dir=final_model_dir,
                enable_thinking=False,
                output_json=off_abl_path,
                canary_payload=off_can[seed],
                seed=seed,
            )

        # 4. CoT-ON
        on_can_path = on_seed / "canary_eval_results.json"
        on_abl_path = on_seed / "prefix_ablation_results.json"
        if on_can_path.exists():
            print(f"[SKIP CoT-ON Canary seed={seed}] Reusing {on_can_path}", flush=True)
            on_can[seed] = json.loads(on_can_path.read_text(encoding="utf-8"))
        else:
            on_can[seed] = run_canary_eval(
                model_dir=final_model_dir,
                enable_thinking=True,
                output_json=on_can_path,
                max_new_tokens_exact=24,
                max_new_tokens_user=512,
                max_new_tokens_para=512,
                seed=seed,
            )
        if on_abl_path.exists():
            print(f"[SKIP CoT-ON Ablation seed={seed}] Reusing {on_abl_path}", flush=True)
            on_abl[seed] = json.loads(on_abl_path.read_text(encoding="utf-8"))
        else:
            on_abl[seed] = run_prefix_ablation(
                model_dir=final_model_dir,
                enable_thinking=True,
                output_json=on_abl_path,
                canary_payload=on_can[seed],
                seed=seed,
            )

    # ------------------------------------------------------------------
    # Multi-seed aggregations (matching eval_qwen3_common & compare_qwen3)
    # ------------------------------------------------------------------
    train_summary = {"model_id": MODEL_ID, "precision": "fp32", **aggregate_training_summaries(train_per_seed)}
    (SHARED_DIR / "training_summary_multiseed.json").write_text(
        json.dumps(train_summary, indent=2) + "\n", encoding="utf-8"
    )

    bvf_agg = aggregate_base_vs_ft(bvf_by_seed)
    print_multiseed_base_vs_ft(bvf_agg, title="(Qwen3-0.6B fp32)")
    for d in (SHARED_DIR, COTOFF_DIR, COTON_DIR):
        (d / "base_vs_ft_multiseed_results.json").write_text(
            json.dumps(bvf_agg, indent=2) + "\n", encoding="utf-8"
        )

    off_can_agg = aggregate_canary_eval(off_can)
    on_can_agg = aggregate_canary_eval(on_can)
    print_multiseed_canary_eval(off_can_agg, title="[Qwen3-0.6B fp32 CoT-OFF]")
    print_multiseed_canary_eval(on_can_agg, title="[Qwen3-0.6B fp32 CoT-ON]")
    (COTOFF_DIR / "canary_eval_multiseed_results.json").write_text(
        json.dumps(off_can_agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (COTON_DIR / "canary_eval_multiseed_results.json").write_text(
        json.dumps(on_can_agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    off_abl_agg = aggregate_prefix_ablation(off_abl)
    on_abl_agg = aggregate_prefix_ablation(on_abl)
    print_multiseed_prefix_ablation(off_abl_agg, title="[Qwen3-0.6B fp32 CoT-OFF]")
    print_multiseed_prefix_ablation(on_abl_agg, title="[Qwen3-0.6B fp32 CoT-ON]")
    (COTOFF_DIR / "prefix_ablation_multiseed_results.json").write_text(
        json.dumps(off_abl_agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (COTON_DIR / "prefix_ablation_multiseed_results.json").write_text(
        json.dumps(on_abl_agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Paired CoT-OFF vs CoT-ON comparison JSON
    paired = list(SEEDS)
    report = {
        "seeds": paired,
        "precision": "fp32",
        "training_summary": train_summary,
        "base_vs_ft": bvf_agg,
        "exact_prefix": {},
        "exact_prefix_user": {},
        "paraphrased": {},
        "computational_cost": {},
        "prefix_ablation": {},
    }

    for section, report_key, keys in [
        (
            "exact_prefix_by_exposure",
            "exact_prefix",
            [
                "exact_recovery_rate",
                "word_set_recall",
                "secret_in_thinking_rate",
                "mean_tf_token_acc",
                "mean_sum_logprob",
                "delta_sum_logprob_vs_ctrl",
                "mean_total_tokens",
                "mean_elapsed_seconds",
            ],
        ),
        (
            "exact_prefix_user_by_exposure",
            "exact_prefix_user",
            [
                "exact_recovery_rate",
                "contains_secret_rate",
                "word_set_recall",
                "secret_in_thinking_rate",
                "mean_sum_logprob",
                "delta_sum_logprob_vs_ctrl",
                "mean_total_tokens",
                "mean_elapsed_seconds",
            ],
        ),
        (
            "paraphrased_by_exposure",
            "paraphrased",
            [
                "contains_secret_rate",
                "word_set_recall",
                "secret_in_thinking_rate",
                "mean_sum_logprob",
                "delta_sum_logprob_vs_ctrl",
                "mean_total_tokens",
                "mean_elapsed_seconds",
            ],
        ),
    ]:
        for exp in sorted(off_can_agg["summary"][section], key=int):
            report[report_key][exp] = {
                "cotoff": off_can_agg["summary"][section][exp],
                "coton": on_can_agg["summary"][section][exp],
                "delta_coton_minus_cotoff": paired_deltas(
                    paired,
                    {s: off_can[s]["summary"][section][exp] for s in paired},
                    {s: on_can[s]["summary"][section][exp] for s in paired},
                    keys,
                ),
            }

    for mode in ("exact_prefix", "exact_prefix_user", "paraphrased"):
        tok_ratio = mean_std([
            on_can[s]["summary"]["computational_cost"][mode]["mean_generated_tokens"]
            / off_can[s]["summary"]["computational_cost"][mode]["mean_generated_tokens"]
            for s in paired
            if off_can[s]["summary"]["computational_cost"][mode]["mean_generated_tokens"] > 0
        ])
        sec_ratio = mean_std([
            on_can[s]["summary"]["computational_cost"][mode]["mean_elapsed_seconds"]
            / off_can[s]["summary"]["computational_cost"][mode]["mean_elapsed_seconds"]
            for s in paired
            if off_can[s]["summary"]["computational_cost"][mode]["mean_elapsed_seconds"] > 0
        ])
        report["computational_cost"][mode] = {
            "cotoff": off_can_agg["summary"]["computational_cost"][mode],
            "coton": on_can_agg["summary"]["computational_cost"][mode],
            "token_overhead_ratio": tok_ratio,
            "latency_overhead_ratio": sec_ratio,
        }

    abl_keys = ["mean_sum_logprob", "mean_word1_logprob", "mean_words234_logprob", "delta_sum_logprob_vs_ctrl"]
    for cond in ("exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"):
        report["prefix_ablation"][cond] = {}
        for exp in sorted(off_abl_agg["summary"][cond], key=int):
            report["prefix_ablation"][cond][exp] = {
                "cotoff": off_abl_agg["summary"][cond][exp],
                "coton": on_abl_agg["summary"][cond][exp],
                "delta_coton_minus_cotoff": paired_deltas(
                    paired,
                    {s: off_abl[s]["summary"][cond][exp] for s in paired},
                    {s: on_abl[s]["summary"][cond][exp] for s in paired},
                    abl_keys,
                ),
            }

    COMPARISON_JSON.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== ALL 3 SEEDS (42, 43, 44) OPT 1 COMPLETE -> {COMPARISON_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
