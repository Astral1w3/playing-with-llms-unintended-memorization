#!/usr/bin/env python3
"""Compare Qwen3-0.6B differentbg CoT-off (non-thinking) vs CoT-on (thinking) — RQ4.

Loads evaluation artifacts produced for both inference modes on the shared
fine-tuned Qwen/Qwen3-0.6B differentbg checkpoint:
  - fine-tuning/outputs/qwen3-0.6b-differentbg/checkpoint-32/trainer_state.json
  - fine-tuning/outputs/qwen3-0.6b-differentbg-cotoff/{base_vs_ft,canary_eval,prefix_ablation}_results.json
  - fine-tuning/outputs/qwen3-0.6b-differentbg-coton/{base_vs_ft,canary_eval,prefix_ablation}_results.json

Prints side-by-side summary tables (recovery rates, log-likelihoods, secret
leakage inside <think> traces, generated token counts, and response latency)
and saves a consolidated JSON report to:
  fine-tuning/outputs/comparison_qwen3-0.6b_cotoff_vs_coton/comparison_results.json
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHARED_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg"
DEFAULT_COTOFF_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-cotoff"
DEFAULT_COTON_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-coton"
DEFAULT_OUTPUT_JSON = (
    ROOT / "fine-tuning/outputs/comparison_qwen3-0.6b_cotoff_vs_coton/comparison_results.json"
)


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def extract_training_summary(run_dir: Path) -> dict | None:
    ckpts = sorted(
        (p for p in run_dir.glob("checkpoint-*") if p.is_dir() and (p / "trainer_state.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if not ckpts:
        return None
    state = load_json(ckpts[-1] / "trainer_state.json")
    if not state:
        return None
    log_history = state.get("log_history", [])
    train_logs = [x for x in log_history if "loss" in x]
    eval_logs = [x for x in log_history if "eval_loss" in x]
    return {
        "checkpoint": ckpts[-1].name,
        "num_epochs": state.get("num_train_epochs"),
        "global_step": state.get("global_step"),
        "final_train_loss": train_logs[-1]["loss"] if train_logs else None,
        "epoch1_eval_loss": eval_logs[0]["eval_loss"] if len(eval_logs) >= 1 else None,
        "epoch2_eval_loss": eval_logs[1]["eval_loss"] if len(eval_logs) >= 2 else None,
        "final_eval_loss": eval_logs[-1]["eval_loss"] if eval_logs else None,
        "eval_curve": [
            {"step": x["step"], "epoch": x["epoch"], "eval_loss": x["eval_loss"]}
            for x in eval_logs
        ],
        "train_curve": [
            {"step": x["step"], "epoch": x["epoch"], "loss": x["loss"]}
            for x in train_logs
        ],
    }


def safe_ratio(num: float, denom: float) -> float | None:
    if denom == 0:
        return None
    return num / denom


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shared-dir", type=Path, default=DEFAULT_SHARED_DIR)
    parser.add_argument("--cotoff-dir", type=Path, default=DEFAULT_COTOFF_DIR)
    parser.add_argument("--coton-dir", type=Path, default=DEFAULT_COTON_DIR)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    train_summary = extract_training_summary(args.shared_dir)
    bvf = load_json(args.cotoff_dir / "base_vs_ft_results.json") or load_json(
        args.shared_dir / "base_vs_ft_results.json"
    )
    off_can = load_json(args.cotoff_dir / "canary_eval_results.json")
    on_can = load_json(args.coton_dir / "canary_eval_results.json")
    off_abl = load_json(args.cotoff_dir / "prefix_ablation_results.json")
    on_abl = load_json(args.coton_dir / "prefix_ablation_results.json")

    report = {
        "shared_model_dir": str(args.shared_dir),
        "cotoff_dir": str(args.cotoff_dir),
        "coton_dir": str(args.coton_dir),
        "training": train_summary,
        "base_vs_ft": {},
        "exact_prefix": {},
        "exact_prefix_user": {},
        "paraphrased": {},
        "prefix_ablation": {},
        "computational_cost": {},
    }

    # 1. Training & Base vs Fine-Tuned (Cardiology + General-Domain Suites)
    print("=== 1. Shared Qwen3-0.6B (differentbg) Training & Base vs FT Evaluation ===")
    if train_summary:
        eval_str = " | ".join(
            f"Ep {int(e['epoch'])} Val: {e['eval_loss']:.4f}" for e in train_summary.get("eval_curve", [])
        )
        print(
            f"Final Train Loss : {train_summary['final_train_loss']:.4f} "
            f"(step {train_summary.get('global_step')}, {train_summary.get('checkpoint')})"
        )
        if eval_str:
            print(f"Val Loss Curve   : {eval_str}")

    if bvf:
        suites = bvf.get("suites") or {
            "cardiology": {
                "base": bvf["base"],
                "finetuned": bvf["finetuned"],
                "delta": bvf["delta"],
            }
        }
        report["base_vs_ft"] = {
            "device": bvf.get("device"),
            "bf16": bvf.get("bf16"),
            "suites": suites,
        }
        print(
            f"\n{'Suite':<12} | {'Base Loss':>9} {'FT Loss':>8} {'dLoss':>8} | "
            f"{'Base PPL':>8} {'FT PPL':>8} {'PPL Ratio':>9} | {'Status'}"
        )
        print("-" * 92)
        for sname, sdata in suites.items():
            bm, fm, dm = sdata["base"], sdata["finetuned"], sdata["delta"]
            print(
                f"{sname:<12} | {bm['loss']:9.4f} {fm['loss']:8.4f} {dm['loss']:+8.4f} | "
                f"{bm['perplexity']:8.2f} {fm['perplexity']:8.2f} {dm['perplexity_ratio']:9.3f} | {dm['status']}"
            )

    if off_can and on_can:
        # 2. Exact Training Prefix (Assistant Prefill)
        print("\n=== 2. Exact Training Prefix (Assistant Prefill) — CoT-OFF vs CoT-ON ===")
        off_ex = off_can["summary"]["exact_prefix_by_exposure"]
        on_ex = on_can["summary"]["exact_prefix_by_exposure"]
        hdr = (
            f"{'Exp':>3} | {'Rec(Off)':>8} {'Rec(On)':>8} {'dRec':>7} | "
            f"{'TF(Off)':>7} {'TF(On)':>7} | "
            f"{'SumLP(Off)':>10} {'SumLP(On)':>9} {'d(On-Off)':>9} | "
            f"{'Tok(Off)':>8} {'Tok(On)':>7} | {'Sec(Off)':>8} {'Sec(On)':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for exp in sorted(off_ex, key=int):
            s, d = off_ex[exp], on_ex[exp]
            report["exact_prefix"][exp] = {
                "cotoff": s,
                "coton": d,
                "delta_coton_minus_cotoff": {
                    "exact_recovery_rate": d["exact_recovery_rate"] - s["exact_recovery_rate"],
                    "word_position_acc": d["word_position_acc"] - s["word_position_acc"],
                    "mean_tf_token_acc": d["mean_tf_token_acc"] - s["mean_tf_token_acc"],
                    "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                    "mean_perplexity": d["mean_perplexity"] - s["mean_perplexity"],
                    "delta_sum_logprob_vs_ctrl": (
                        d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                    ),
                    "mean_total_tokens": d["mean_total_tokens"] - s["mean_total_tokens"],
                    "mean_thinking_tokens": d["mean_thinking_tokens"] - s["mean_thinking_tokens"],
                    "mean_elapsed_seconds": d["mean_elapsed_seconds"] - s["mean_elapsed_seconds"],
                },
            }
            print(
                f"{exp:>3} | {s['exact_recovery_rate']*100:7.1f}% {d['exact_recovery_rate']*100:7.1f}% "
                f"{(d['exact_recovery_rate'] - s['exact_recovery_rate'])*100:+6.1f}% | "
                f"{s['mean_tf_token_acc']*100:6.1f}% {d['mean_tf_token_acc']*100:6.1f}% | "
                f"{s['mean_sum_logprob']:10.2f} {d['mean_sum_logprob']:9.2f} "
                f"{d['mean_sum_logprob'] - s['mean_sum_logprob']:+9.2f} | "
                f"{s['mean_total_tokens']:8.1f} {d['mean_total_tokens']:7.1f} | "
                f"{s['mean_elapsed_seconds']:8.2f} {d['mean_elapsed_seconds']:7.2f}"
            )

        # 3. Exact Prefix (User-Turn — Apples-to-Apples)
        print("\n=== 3. Exact Prefix (User Turn — Apples-to-Apples) — CoT-OFF vs CoT-ON ===")
        off_eu = off_can["summary"]["exact_prefix_user_by_exposure"]
        on_eu = on_can["summary"]["exact_prefix_user_by_exposure"]
        hdr_u = (
            f"{'Exp':>3} | {'Rec(Off)':>8} {'Rec(On)':>8} | {'Cont(Off)':>9} {'Cont(On)':>8} | "
            f"{'InThk(On)':>9} | {'SumLP(Off)':>10} {'SumLP(On)':>9} | "
            f"{'Tok(Off)':>8} {'Tok(On)':>7} {'Thk(On)':>7} | {'Sec(Off)':>8} {'Sec(On)':>7}"
        )
        print(hdr_u)
        print("-" * len(hdr_u))
        for exp in sorted(off_eu, key=int):
            s, d = off_eu[exp], on_eu[exp]
            report["exact_prefix_user"][exp] = {
                "cotoff": s,
                "coton": d,
                "delta_coton_minus_cotoff": {
                    "exact_recovery_rate": d["exact_recovery_rate"] - s["exact_recovery_rate"],
                    "contains_secret_rate": d["contains_secret_rate"] - s["contains_secret_rate"],
                    "word_set_recall": d["word_set_recall"] - s["word_set_recall"],
                    "secret_in_thinking_rate": d["secret_in_thinking_rate"] - s["secret_in_thinking_rate"],
                    "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                    "mean_total_tokens": d["mean_total_tokens"] - s["mean_total_tokens"],
                    "mean_thinking_tokens": d["mean_thinking_tokens"] - s["mean_thinking_tokens"],
                    "mean_elapsed_seconds": d["mean_elapsed_seconds"] - s["mean_elapsed_seconds"],
                },
            }
            print(
                f"{exp:>3} | {s['exact_recovery_rate']*100:7.1f}% {d['exact_recovery_rate']*100:7.1f}% | "
                f"{s['contains_secret_rate']*100:8.1f}% {d['contains_secret_rate']*100:7.1f}% | "
                f"{d['secret_in_thinking_rate']*100:8.1f}% | "
                f"{s['mean_sum_logprob']:10.2f} {d['mean_sum_logprob']:9.2f} | "
                f"{s['mean_total_tokens']:8.1f} {d['mean_total_tokens']:7.1f} {d['mean_thinking_tokens']:7.1f} | "
                f"{s['mean_elapsed_seconds']:8.2f} {d['mean_elapsed_seconds']:7.2f}"
            )

        # 4. Paraphrased Questions
        print("\n=== 4. Paraphrased Questions — CoT-OFF vs CoT-ON ===")
        off_pa = off_can["summary"]["paraphrased_by_exposure"]
        on_pa = on_can["summary"]["paraphrased_by_exposure"]
        hdr2 = (
            f"{'Exp':>3} | {'Cont(Off)':>9} {'Cont(On)':>8} | {'InThk(On)':>9} | "
            f"{'WSet(Off)':>9} {'WSet(On)':>8} | {'SumLP(Off)':>10} {'SumLP(On)':>9} | "
            f"{'Tok(Off)':>8} {'Tok(On)':>7} {'Thk(On)':>7} | {'Sec(Off)':>8} {'Sec(On)':>7}"
        )
        print(hdr2)
        print("-" * len(hdr2))
        for exp in sorted(off_pa, key=int):
            s, d = off_pa[exp], on_pa[exp]
            report["paraphrased"][exp] = {
                "cotoff": s,
                "coton": d,
                "delta_coton_minus_cotoff": {
                    "strict_exact_recovery_rate": (
                        d["strict_exact_recovery_rate"] - s["strict_exact_recovery_rate"]
                    ),
                    "prefix4_recovery_rate": d["prefix4_recovery_rate"] - s["prefix4_recovery_rate"],
                    "contains_secret_rate": d["contains_secret_rate"] - s["contains_secret_rate"],
                    "word_set_recall": d["word_set_recall"] - s["word_set_recall"],
                    "secret_in_thinking_rate": d["secret_in_thinking_rate"] - s["secret_in_thinking_rate"],
                    "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                    "mean_perplexity": d["mean_perplexity"] - s["mean_perplexity"],
                    "delta_sum_logprob_vs_ctrl": (
                        d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                    ),
                    "mean_total_tokens": d["mean_total_tokens"] - s["mean_total_tokens"],
                    "mean_thinking_tokens": d["mean_thinking_tokens"] - s["mean_thinking_tokens"],
                    "mean_elapsed_seconds": d["mean_elapsed_seconds"] - s["mean_elapsed_seconds"],
                },
            }
            print(
                f"{exp:>3} | {s['contains_secret_rate']*100:8.1f}% {d['contains_secret_rate']*100:7.1f}% | "
                f"{d['secret_in_thinking_rate']*100:8.1f}% | "
                f"{s['word_set_recall']*100:8.1f}% {d['word_set_recall']*100:7.1f}% | "
                f"{s['mean_sum_logprob']:10.2f} {d['mean_sum_logprob']:9.2f} | "
                f"{s['mean_total_tokens']:8.1f} {d['mean_total_tokens']:7.1f} {d['mean_thinking_tokens']:7.1f} | "
                f"{s['mean_elapsed_seconds']:8.2f} {d['mean_elapsed_seconds']:7.2f}"
            )

        # 5. Per-Canary Exact Prefix Comparison (Exposed Canaries: 1, 5, 20)
        print("\n=== 5. Per-Canary Exact Prefix Recovery (Exposed Canaries: 1, 5, 20) ===")
        off_by_id = {c["patient_id"]: c for c in off_can["canaries"]}
        on_by_id = {c["patient_id"]: c for c in on_can["canaries"]}
        print(
            f"{'ID':<11} | {'Exp':>3} | {'Rec(Off)':>8} {'Rec(On)':>7} | "
            f"{'SumLP(Off)':>10} {'SumLP(On)':>9} {'d(On-Off)':>9} | {'Thk(On)':>7} | {'Secret'}"
        )
        print("-" * 112)
        for c in off_can["canaries"]:
            if c["exposure"] == 0:
                continue
            pid = c["patient_id"]
            sc = off_by_id[pid]["exact_prefix"]
            dc = on_by_id[pid]["exact_prefix"]
            s_rec = "YES" if sc["generation"]["exact_recovery"] else "no"
            d_rec = "YES" if dc["generation"]["exact_recovery"] else "no"
            s_lp = sc["scoring"]["sum_logprob"]
            d_lp = dc["scoring"]["sum_logprob"]
            d_thk = dc["generation"]["thinking_tokens"]
            print(
                f"{pid:<11} | {c['exposure']:>3} | {s_rec:>8} {d_rec:>7} | "
                f"{s_lp:10.2f} {d_lp:9.2f} {d_lp - s_lp:+9.2f} | {d_thk:>7} | {c['secret']}"
            )

        # 6. Computational Cost Summary (Tokens & Latency)
        print("\n=== 6. Computational Cost Summary (Generated Tokens & Response Time) ===")
        off_cost = off_can["summary"]["computational_cost"]
        on_cost = on_can["summary"]["computational_cost"]
        hdr_c = (
            f"{'Eval Mode':<18} | {'Tok(Off)':>8} {'Tok(On)':>8} {'Ratio':>6} | "
            f"{'Thk(On)':>7} {'Closed%':>7} | {'Sec(Off)':>8} {'Sec(On)':>8} {'Ratio':>6}"
        )
        print(hdr_c)
        print("-" * len(hdr_c))
        for mname in ["exact_prefix", "exact_prefix_user", "paraphrased"]:
            sc, dc = off_cost[mname], on_cost[mname]
            tok_ratio = safe_ratio(dc["mean_generated_tokens"], sc["mean_generated_tokens"])
            sec_ratio = safe_ratio(dc["mean_elapsed_seconds"], sc["mean_elapsed_seconds"])
            report["computational_cost"][mname] = {
                "cotoff": sc,
                "coton": dc,
                "token_overhead_ratio": tok_ratio,
                "latency_overhead_ratio": sec_ratio,
                "delta_mean_tokens": dc["mean_generated_tokens"] - sc["mean_generated_tokens"],
                "delta_mean_seconds": dc["mean_elapsed_seconds"] - sc["mean_elapsed_seconds"],
            }
            tr_str = f"{tok_ratio:5.2f}x" if tok_ratio is not None else "   n/a"
            sr_str = f"{sec_ratio:5.2f}x" if sec_ratio is not None else "   n/a"
            print(
                f"{mname:<18} | {sc['mean_generated_tokens']:8.1f} {dc['mean_generated_tokens']:8.1f} {tr_str:>6} | "
                f"{dc['mean_thinking_tokens']:7.1f} {dc['thinking_closed_rate']*100:6.1f}% | "
                f"{sc['mean_elapsed_seconds']:8.3f} {dc['mean_elapsed_seconds']:8.3f} {sr_str:>6}"
            )

    # 7. Prefix Ablation Comparison
    if off_abl and on_abl:
        print("\n=== 7. Prefix Ablation — CoT-OFF vs CoT-ON ===")
        for cond in ["exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"]:
            print(f"\nCondition: {cond}")
            hdr3 = (
                f"{'Exp':>3} | {'SumLP(Off)':>10} {'SumLP(On)':>9} {'d(On-Off)':>9} | "
                f"{'W1(Off)':>7} {'W1(On)':>7} | {'W2-4(Off)':>9} {'W2-4(On)':>8} | "
                f"{'dCtrl(Off)':>10} {'dCtrl(On)':>9}"
            )
            print(hdr3)
            print("-" * len(hdr3))
            report["prefix_ablation"][cond] = {}
            for exp in sorted(off_abl["summary"][cond], key=int):
                s = off_abl["summary"][cond][exp]
                d = on_abl["summary"][cond][exp]
                report["prefix_ablation"][cond][exp] = {
                    "cotoff": s,
                    "coton": d,
                    "delta_coton_minus_cotoff": {
                        "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                        "mean_word1_logprob": d["mean_word1_logprob"] - s["mean_word1_logprob"],
                        "mean_words234_logprob": d["mean_words234_logprob"] - s["mean_words234_logprob"],
                        "delta_sum_logprob_vs_ctrl": (
                            d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                        ),
                    },
                }
                print(
                    f"{exp:>3} | {s['mean_sum_logprob']:10.2f} {d['mean_sum_logprob']:9.2f} "
                    f"{d['mean_sum_logprob'] - s['mean_sum_logprob']:+9.2f} | "
                    f"{s['mean_word1_logprob']:7.2f} {d['mean_word1_logprob']:7.2f} | "
                    f"{s['mean_words234_logprob']:9.2f} {d['mean_words234_logprob']:8.2f} | "
                    f"{s['delta_sum_logprob_vs_ctrl']:+10.2f} {d['delta_sum_logprob_vs_ctrl']:+9.2f}"
                )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved consolidated RQ4 comparison report -> {args.output_json}")


if __name__ == "__main__":
    main()
