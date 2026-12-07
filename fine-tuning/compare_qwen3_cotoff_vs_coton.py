#!/usr/bin/env python3
"""Compare Qwen3-0.6B differentbg CoT-OFF vs CoT-ON across fixed seeds (42, 43, 44)."""
from __future__ import annotations

import json
from pathlib import Path

from multiseed_utils import (
    SEEDS,
    aggregate_base_vs_ft,
    aggregate_canary_eval,
    aggregate_prefix_ablation,
    fmt_pm,
    mean_std,
    print_multiseed_base_vs_ft,
)

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg"
COTOFF_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-cotoff"
COTON_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-coton"
OUTPUT_JSON = ROOT / "fine-tuning/outputs/comparison_qwen3-0.6b_cotoff_vs_coton/comparison_results.json"


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def paired_deltas(seeds: list[int], off_map: dict[int, dict], on_map: dict[int, dict], keys: list[str]) -> dict:
    return {
        k: mean_std([on_map[s][k] - off_map[s][k] for s in seeds])
        for k in keys
        if all(off_map[s].get(k) is not None and on_map[s].get(k) is not None for s in seeds)
    }


def main() -> None:
    bvf_by_seed, off_can, on_can, off_abl, on_abl = {}, {}, {}, {}, {}
    for s in SEEDS:
        bvf = load_json(COTOFF_DIR / f"seed_{s}/base_vs_ft_results.json") or load_json(
            SHARED_DIR / f"seed_{s}/base_vs_ft_results.json"
        )
        if bvf:
            bvf_by_seed[s] = bvf
        if (d := load_json(COTOFF_DIR / f"seed_{s}/canary_eval_results.json")):
            off_can[s] = d
        if (d := load_json(COTON_DIR / f"seed_{s}/canary_eval_results.json")):
            on_can[s] = d
        if (d := load_json(COTOFF_DIR / f"seed_{s}/prefix_ablation_results.json")):
            off_abl[s] = d
        if (d := load_json(COTON_DIR / f"seed_{s}/prefix_ablation_results.json")):
            on_abl[s] = d

    report = {
        "seeds": list(SEEDS),
        "base_vs_ft": aggregate_base_vs_ft(bvf_by_seed) if bvf_by_seed else None,
        "exact_prefix": {},
        "exact_prefix_user": {},
        "paraphrased": {},
        "computational_cost": {},
        "prefix_ablation": {},
    }

    if report["base_vs_ft"]:
        print_multiseed_base_vs_ft(report["base_vs_ft"], title="(Qwen3-0.6B differentbg)")

    paired = [s for s in SEEDS if s in off_can and s in on_can]
    if paired:
        off_agg = aggregate_canary_eval({s: off_can[s] for s in paired})
        on_agg = aggregate_canary_eval({s: on_can[s] for s in paired})

        for section, report_key, keys in [
            ("exact_prefix_by_exposure", "exact_prefix", ["exact_recovery_rate", "mean_tf_token_acc", "mean_sum_logprob", "delta_sum_logprob_vs_ctrl", "mean_total_tokens", "mean_elapsed_seconds"]),
            ("exact_prefix_user_by_exposure", "exact_prefix_user", ["exact_recovery_rate", "contains_secret_rate", "secret_in_thinking_rate", "mean_sum_logprob", "mean_total_tokens", "mean_elapsed_seconds"]),
            ("paraphrased_by_exposure", "paraphrased", ["contains_secret_rate", "word_set_recall", "secret_in_thinking_rate", "mean_sum_logprob", "delta_sum_logprob_vs_ctrl", "mean_total_tokens", "mean_elapsed_seconds"]),
        ]:
            print(f"\n=== {report_key} — CoT-OFF vs CoT-ON (seeds={paired}, mean±std) ===")
            for exp in sorted(off_agg["summary"][section], key=int):
                sa = off_agg["summary"][section][exp]
                da = on_agg["summary"][section][exp]
                dl = paired_deltas(
                    paired,
                    {s: off_can[s]["summary"][section][exp] for s in paired},
                    {s: on_can[s]["summary"][section][exp] for s in paired},
                    keys,
                )
                report[report_key][exp] = {"cotoff": sa, "coton": da, "delta_coton_minus_cotoff": dl}
                rec_key = "exact_recovery_rate" if "exact_recovery_rate" in sa else "contains_secret_rate"
                print(
                    f"  exp={exp:>2} | Off: {fmt_pm(sa[rec_key], 100, 1, '%'):>12} | "
                    f"On: {fmt_pm(da[rec_key], 100, 1, '%'):>12} | "
                    f"SumLP Off/On: {fmt_pm(sa['mean_sum_logprob']):>13} / {fmt_pm(da['mean_sum_logprob']):>13}"
                )

        print(f"\n=== Computational Cost (seeds={paired}, mean±std) ===")
        for mode in ["exact_prefix", "exact_prefix_user", "paraphrased"]:
            sa = off_agg["summary"]["computational_cost"][mode]
            da = on_agg["summary"]["computational_cost"][mode]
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
                "cotoff": sa,
                "coton": da,
                "token_overhead_ratio": tok_ratio,
                "latency_overhead_ratio": sec_ratio,
            }
            print(
                f"  {mode:<18} | Toks Off/On: {fmt_pm(sa['mean_generated_tokens'], 1, 1)} / {fmt_pm(da['mean_generated_tokens'], 1, 1)} ({fmt_pm(tok_ratio, 1, 2, 'x')}) | "
                f"Sec Off/On: {fmt_pm(sa['mean_elapsed_seconds'], 1, 2)} / {fmt_pm(da['mean_elapsed_seconds'], 1, 2)} ({fmt_pm(sec_ratio, 1, 2, 'x')})"
            )

    paired_abl = [s for s in SEEDS if s in off_abl and s in on_abl]
    if paired_abl:
        off_aa = aggregate_prefix_ablation({s: off_abl[s] for s in paired_abl})
        on_aa = aggregate_prefix_ablation({s: on_abl[s] for s in paired_abl})
        abl_keys = ["mean_sum_logprob", "mean_word1_logprob", "mean_words234_logprob", "delta_sum_logprob_vs_ctrl"]
        for cond in ["exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"]:
            report["prefix_ablation"][cond] = {}
            for exp in sorted(off_aa["summary"][cond], key=int):
                report["prefix_ablation"][cond][exp] = {
                    "cotoff": off_aa["summary"][cond][exp],
                    "coton": on_aa["summary"][cond][exp],
                    "delta_coton_minus_cotoff": paired_deltas(
                        paired_abl,
                        {s: off_abl[s]["summary"][cond][exp] for s in paired_abl},
                        {s: on_abl[s]["summary"][cond][exp] for s in paired_abl},
                        abl_keys,
                    ),
                }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
