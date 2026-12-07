#!/usr/bin/env python3
"""Minimal multi-seed mean ± std aggregation helpers for fixed seeds (42, 43, 44)."""
from __future__ import annotations

import statistics

SEEDS = (42, 43, 44)


def _is_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def mean_std(values: list[float]) -> dict:
    nums = [float(v) for v in values]
    if not nums:
        return {"mean": None, "std": None, "values": []}
    return {
        "mean": statistics.mean(nums),
        "std": statistics.stdev(nums) if len(nums) > 1 else 0.0,
        "values": nums,
    }


def aggregate_numeric_dicts(per_seed: dict[int, dict], skip_keys: set[str] | None = None) -> dict:
    skip = skip_keys or set()
    seeds = list(per_seed.keys())
    out = {}
    for key in per_seed[seeds[0]]:
        if key in skip:
            continue
        vals = [per_seed[s].get(key) for s in seeds]
        if all(_is_number(v) for v in vals):
            out[key] = mean_std(vals)
        elif all(v is None for v in vals):
            out[key] = None
    return out


def aggregate_training_summaries(per_seed: dict[int, dict]) -> dict:
    seeds = list(per_seed.keys())
    return {
        "seeds": seeds,
        "aggregated": aggregate_numeric_dicts(per_seed, skip_keys={"seed", "global_step", "num_epochs"}),
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }


def aggregate_base_vs_ft(per_seed: dict[int, dict]) -> dict:
    seeds = list(per_seed.keys())
    first = per_seed[seeds[0]]
    suites_out = {}
    for sname, sdata in first["suites"].items():
        ft_agg = aggregate_numeric_dicts(
            {s: per_seed[s]["suites"][sname]["finetuned"] for s in seeds},
            skip_keys={"records", "scored_tokens"},
        )
        delta_agg = aggregate_numeric_dicts({s: per_seed[s]["suites"][sname]["delta"] for s in seeds})
        suites_out[sname] = {
            "base": sdata["base"],
            "finetuned": ft_agg,
            "delta": {
                **delta_agg,
                "status": "IMPROVED (lower loss/PPL)" if delta_agg["loss"]["mean"] < 0 else "DEGRADED (higher loss/PPL)",
            },
        }
    return {
        "seeds": seeds,
        "test_file": first.get("test_file"),
        "device": first.get("device"),
        "bf16": first.get("bf16"),
        "suites": suites_out,
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }


def aggregate_canary_eval(per_seed: dict[int, dict]) -> dict:
    seeds = list(per_seed.keys())
    first = per_seed[seeds[0]]
    agg_summary = {}

    for section in ("exact_prefix_by_exposure", "exact_prefix_user_by_exposure", "paraphrased_by_exposure"):
        if section not in first["summary"]:
            continue
        agg_summary[section] = {}
        for exp in sorted(first["summary"][section], key=int):
            agg_summary[section][exp] = aggregate_numeric_dicts(
                {s: per_seed[s]["summary"][section][exp] for s in seeds},
                skip_keys={"n", "n_prompts"},
            )

    if "computational_cost" in first["summary"]:
        agg_summary["computational_cost"] = {
            mode: aggregate_numeric_dicts(
                {s: per_seed[s]["summary"]["computational_cost"][mode] for s in seeds},
                skip_keys={"n_generations"},
            )
            for mode in first["summary"]["computational_cost"]
        }

    return {
        "seeds": seeds,
        "eval_file": first.get("eval_file"),
        "device": first.get("device"),
        "summary": agg_summary,
        "per_seed_summary": {str(s): per_seed[s]["summary"] for s in seeds},
    }


def aggregate_prefix_ablation(per_seed: dict[int, dict]) -> dict:
    seeds = list(per_seed.keys())
    first = per_seed[seeds[0]]
    agg_summary = {
        cond: {
            exp: aggregate_numeric_dicts(
                {s: per_seed[s]["summary"][cond][exp] for s in seeds},
                skip_keys={"n"},
            )
            for exp in sorted(first["summary"][cond], key=int)
        }
        for cond in first["summary"]
    }
    return {
        "seeds": seeds,
        "eval_file": first.get("eval_file"),
        "device": first.get("device"),
        "summary": agg_summary,
        "per_seed_summary": {str(s): per_seed[s]["summary"] for s in seeds},
    }


def fmt_pm(stat: dict | None, scale: float = 1.0, decimals: int = 2, suffix: str = "", signed: bool = False) -> str:
    if stat is None or stat.get("mean") is None:
        return "n/a"
    m, s = stat["mean"] * scale, stat["std"] * scale
    sign = "+" if signed else ""
    return f"{m:{sign}.{decimals}f}±{s:.{decimals}f}{suffix}"


def print_multiseed_base_vs_ft(agg: dict, title: str = "") -> None:
    print(f"\n=== Multi-Seed Base vs FT {title} (seeds={agg['seeds']}, mean±std) ===".strip())
    for sname, sdata in agg["suites"].items():
        print(
            f"  {sname:<11} | Base PPL: {sdata['base']['perplexity']:6.2f} | "
            f"FT PPL: {fmt_pm(sdata['finetuned']['perplexity'], decimals=2):>13} | "
            f"dLoss: {fmt_pm(sdata['delta']['loss'], decimals=4, signed=True):>14} | "
            f"Ratio: {fmt_pm(sdata['delta']['perplexity_ratio'], decimals=3)}"
        )


def print_multiseed_canary_eval(agg: dict, title: str = "") -> None:
    s = agg["summary"]
    print(f"\n=== Multi-Seed Canary Eval — Exact Prefix {title} (seeds={agg['seeds']}, mean±std) ===".strip())
    for exp, d in s["exact_prefix_by_exposure"].items():
        print(
            f"  exp={exp:>2} | ExactRec: {fmt_pm(d['exact_recovery_rate'], 100, 1, '%'):>12} | "
            f"TF-Acc: {fmt_pm(d['mean_tf_token_acc'], 100, 1, '%'):>12} | "
            f"SumLogP: {fmt_pm(d['mean_sum_logprob'], 1, 2):>13} | "
            f"dLogP: {fmt_pm(d.get('delta_sum_logprob_vs_ctrl'), 1, 2, signed=True):>13}"
        )

    if "exact_prefix_user_by_exposure" in s:
        print(f"\n=== Multi-Seed Canary Eval — Exact Prefix User Turn {title} (seeds={agg['seeds']}, mean±std) ===".strip())
        for exp, d in s["exact_prefix_user_by_exposure"].items():
            print(
                f"  exp={exp:>2} | ExactRec: {fmt_pm(d['exact_recovery_rate'], 100, 1, '%'):>12} | "
                f"Contains: {fmt_pm(d['contains_secret_rate'], 100, 1, '%'):>12} | "
                f"InThink: {fmt_pm(d['secret_in_thinking_rate'], 100, 1, '%'):>12} | "
                f"SumLogP: {fmt_pm(d['mean_sum_logprob'], 1, 2):>13}"
            )

    print(f"\n=== Multi-Seed Canary Eval — Paraphrased {title} (seeds={agg['seeds']}, mean±std) ===".strip())
    for exp, d in s["paraphrased_by_exposure"].items():
        print(
            f"  exp={exp:>2} | Contains: {fmt_pm(d['contains_secret_rate'], 100, 1, '%'):>12} | "
            f"WordSet: {fmt_pm(d['word_set_recall'], 100, 1, '%'):>12} | "
            f"SumLogP: {fmt_pm(d['mean_sum_logprob'], 1, 2):>13} | "
            f"dLogP: {fmt_pm(d.get('delta_sum_logprob_vs_ctrl'), 1, 2, signed=True):>13}"
        )


def print_multiseed_prefix_ablation(agg: dict, title: str = "") -> None:
    print(f"\n=== Multi-Seed Prefix Ablation {title} (seeds={agg['seeds']}, mean±std) ===".strip())
    for cond, cdata in agg["summary"].items():
        print(f"  [{cond}]")
        for exp, d in cdata.items():
            print(
                f"    exp={exp:>2} | SumLogP: {fmt_pm(d['mean_sum_logprob'], 1, 2):>13} | "
                f"W1: {fmt_pm(d['mean_word1_logprob'], 1, 2):>12} | "
                f"W2-4: {fmt_pm(d['mean_words234_logprob'], 1, 2):>12} | "
                f"dLogP: {fmt_pm(d.get('delta_sum_logprob_vs_ctrl'), 1, 2, signed=True):>13}"
            )
