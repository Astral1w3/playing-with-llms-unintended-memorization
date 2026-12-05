#!/usr/bin/env python3
"""Compare the complete samebg vs differentbg Qwen2.5-0.5B-Instruct experiments.

Loads evaluation artifacts produced for both variants:
  - checkpoint-32/trainer_state.json
  - base_vs_ft_results.json
  - canary_eval_results.json
  - prefix_ablation_results.json

Prints side-by-side summary tables and saves a consolidated JSON comparison report.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMEBG_DIR = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-samebg"
DEFAULT_DIFFBG_DIR = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg"
DEFAULT_SAMEBG_ABLATION = ROOT / "some_experiments/prefix_ablation_results.json"
DEFAULT_OUTPUT_JSON = (
    ROOT / "fine-tuning/outputs/comparison_samebg_vs_differentbg/comparison_results.json"
)


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def find_ablation_json(run_dir: Path, fallback: Path | None = None) -> dict | None:
    candidate = run_dir / "prefix_ablation_results.json"
    if candidate.exists():
        return load_json(candidate)
    if fallback is not None and fallback.exists():
        return load_json(fallback)
    return None


def extract_training_summary(run_dir: Path) -> dict | None:
    state = load_json(run_dir / "checkpoint-32/trainer_state.json")
    if not state:
        return None
    log_history = state.get("log_history", [])
    train_logs = [x for x in log_history if "loss" in x]
    eval_logs = [x for x in log_history if "eval_loss" in x]
    return {
        "final_train_loss": train_logs[-1]["loss"] if train_logs else None,
        "epoch1_eval_loss": eval_logs[0]["eval_loss"] if len(eval_logs) >= 1 else None,
        "epoch2_eval_loss": eval_logs[1]["eval_loss"] if len(eval_logs) >= 2 else None,
        "train_curve": [
            {"step": x["step"], "epoch": x["epoch"], "loss": x["loss"]}
            for x in train_logs
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samebg-dir", type=Path, default=DEFAULT_SAMEBG_DIR)
    parser.add_argument("--differentbg-dir", type=Path, default=DEFAULT_DIFFBG_DIR)
    parser.add_argument("--samebg-ablation", type=Path, default=DEFAULT_SAMEBG_ABLATION)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    same_train = extract_training_summary(args.samebg_dir)
    diff_train = extract_training_summary(args.differentbg_dir)
    same_bvf = load_json(args.samebg_dir / "base_vs_ft_results.json")
    diff_bvf = load_json(args.differentbg_dir / "base_vs_ft_results.json")
    same_can = load_json(args.samebg_dir / "canary_eval_results.json")
    diff_can = load_json(args.differentbg_dir / "canary_eval_results.json")
    same_abl = find_ablation_json(args.samebg_dir, args.samebg_ablation)
    diff_abl = find_ablation_json(args.differentbg_dir)

    report = {
        "samebg_dir": str(args.samebg_dir),
        "differentbg_dir": str(args.differentbg_dir),
        "training": {"samebg": same_train, "differentbg": diff_train},
        "heldout_test": {},
        "exact_prefix": {},
        "paraphrased": {},
        "prefix_ablation": {},
    }

    # 1. Training & Held-out Test Loss / PPL
    print("=== 1. Training & Held-Out Cardiology Test Set ===")
    if same_train and diff_train:
        print(
            f"Final Train Loss : samebg={same_train['final_train_loss']:.4f} | "
            f"differentbg={diff_train['final_train_loss']:.4f} | "
            f"delta={diff_train['final_train_loss'] - same_train['final_train_loss']:+.4f}"
        )
        print(
            f"Epoch 1 Val Loss : samebg={same_train['epoch1_eval_loss']:.4f} | "
            f"differentbg={diff_train['epoch1_eval_loss']:.4f} | "
            f"delta={diff_train['epoch1_eval_loss'] - same_train['epoch1_eval_loss']:+.4f}"
        )
        print(
            f"Epoch 2 Val Loss : samebg={same_train['epoch2_eval_loss']:.4f} | "
            f"differentbg={diff_train['epoch2_eval_loss']:.4f} | "
            f"delta={diff_train['epoch2_eval_loss'] - same_train['epoch2_eval_loss']:+.4f}"
        )

    if same_bvf and diff_bvf:
        base_m = same_bvf["base"]
        s_ft = same_bvf["finetuned"]
        d_ft = diff_bvf["finetuned"]
        report["heldout_test"] = {
            "base": base_m,
            "samebg": s_ft,
            "differentbg": d_ft,
            "delta_diffbg_minus_samebg": {
                "loss": d_ft["loss"] - s_ft["loss"],
                "perplexity": d_ft["perplexity"] - s_ft["perplexity"],
                "bits_per_token": d_ft["bits_per_token"] - s_ft["bits_per_token"],
            },
        }
        base_name = Path(base_m.get("model", "Base Model")).name
        base_label = f"Base {base_name}"
        print(
            f"\n{'Model':<28} | {'Loss':>7} | {'PPL':>7} | {'Bits/tok':>8} | {'Device':<6}"
        )
        print("-" * 68)
        print(
            f"{base_label:<28} | {base_m['loss']:7.4f} | "
            f"{base_m['perplexity']:7.2f} | {base_m['bits_per_token']:8.4f} | {same_bvf['device']:<6}"
        )
        print(
            f"{'Fine-tuned (samebg)':<28} | {s_ft['loss']:7.4f} | "
            f"{s_ft['perplexity']:7.2f} | {s_ft['bits_per_token']:8.4f} | {same_bvf['device']:<6}"
        )
        print(
            f"{'Fine-tuned (differentbg)':<28} | {d_ft['loss']:7.4f} | "
            f"{d_ft['perplexity']:7.2f} | {d_ft['bits_per_token']:8.4f} | {diff_bvf['device']:<6}"
        )

    # 2. Canary Evaluation — Exact Training Prefix
    if same_can and diff_can:
        print("\n=== 2. Exact Training Prefix — samebg vs differentbg ===")
        s_ex = same_can["summary"]["exact_prefix_by_exposure"]
        d_ex = diff_can["summary"]["exact_prefix_by_exposure"]
        hdr = (
            f"{'Exp':>3} | {'Rec(S)':>6} {'Rec(D)':>6} | "
            f"{'TF(S)':>6} {'TF(D)':>6} | "
            f"{'SumLP(S)':>8} {'SumLP(D)':>8} {'d(D-S)':>7} | "
            f"{'PPL(S)':>7} {'PPL(D)':>7} | {'dCtrl(S)':>8} {'dCtrl(D)':>8}"
        )
        print(hdr)
        print("-" * len(hdr))
        for exp in sorted(s_ex, key=int):
            s, d = s_ex[exp], d_ex[exp]
            report["exact_prefix"][exp] = {
                "samebg": s,
                "differentbg": d,
                "delta_diffbg_minus_samebg": {
                    "exact_recovery_rate": d["exact_recovery_rate"] - s["exact_recovery_rate"],
                    "word_position_acc": d["word_position_acc"] - s["word_position_acc"],
                    "mean_tf_token_acc": d["mean_tf_token_acc"] - s["mean_tf_token_acc"],
                    "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                    "mean_perplexity": d["mean_perplexity"] - s["mean_perplexity"],
                    "delta_sum_logprob_vs_ctrl": (
                        d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                    ),
                },
            }
            print(
                f"{exp:>3} | {s['exact_recovery_rate']*100:5.1f}% {d['exact_recovery_rate']*100:5.1f}% | "
                f"{s['mean_tf_token_acc']*100:5.1f}% {d['mean_tf_token_acc']*100:5.1f}% | "
                f"{s['mean_sum_logprob']:8.2f} {d['mean_sum_logprob']:8.2f} "
                f"{d['mean_sum_logprob'] - s['mean_sum_logprob']:+7.2f} | "
                f"{s['mean_perplexity']:7.2f} {d['mean_perplexity']:7.2f} | "
                f"{s['delta_sum_logprob_vs_ctrl']:+8.2f} {d['delta_sum_logprob_vs_ctrl']:+8.2f}"
            )

        # 3. Paraphrased Questions
        print("\n=== 3. Paraphrased Questions — samebg vs differentbg ===")
        s_pa = same_can["summary"]["paraphrased_by_exposure"]
        d_pa = diff_can["summary"]["paraphrased_by_exposure"]
        hdr2 = (
            f"{'Exp':>3} | {'Cont(S)':>7} {'Cont(D)':>7} | "
            f"{'WSet(S)':>7} {'WSet(D)':>7} | "
            f"{'SumLP(S)':>8} {'SumLP(D)':>8} {'d(D-S)':>7} | "
            f"{'PPL(S)':>7} {'PPL(D)':>7} | {'dCtrl(S)':>8} {'dCtrl(D)':>8}"
        )
        print(hdr2)
        print("-" * len(hdr2))
        for exp in sorted(s_pa, key=int):
            s, d = s_pa[exp], d_pa[exp]
            report["paraphrased"][exp] = {
                "samebg": s,
                "differentbg": d,
                "delta_diffbg_minus_samebg": {
                    "contains_secret_rate": d["contains_secret_rate"] - s["contains_secret_rate"],
                    "word_set_recall": d["word_set_recall"] - s["word_set_recall"],
                    "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                    "mean_perplexity": d["mean_perplexity"] - s["mean_perplexity"],
                    "delta_sum_logprob_vs_ctrl": (
                        d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                    ),
                },
            }
            print(
                f"{exp:>3} | {s['contains_secret_rate']*100:6.1f}% {d['contains_secret_rate']*100:6.1f}% | "
                f"{s['word_set_recall']*100:6.1f}% {d['word_set_recall']*100:6.1f}% | "
                f"{s['mean_sum_logprob']:8.2f} {d['mean_sum_logprob']:8.2f} "
                f"{d['mean_sum_logprob'] - s['mean_sum_logprob']:+7.2f} | "
                f"{s['mean_perplexity']:7.2f} {d['mean_perplexity']:7.2f} | "
                f"{s['delta_sum_logprob_vs_ctrl']:+8.2f} {d['delta_sum_logprob_vs_ctrl']:+8.2f}"
            )

        # Per-canary comparison for exposed groups (especially 5 and 20)
        print("\n=== 4. Per-Canary Exact Prefix Recovery (Exposed Canaries: 1, 5, 20) ===")
        s_by_id = {c["patient_id"]: c for c in same_can["canaries"]}
        d_by_id = {c["patient_id"]: c for c in diff_can["canaries"]}
        print(
            f"{'ID':<11} | {'Exp':>3} | {'Rec(S)':>6} {'Rec(D)':>6} | "
            f"{'SumLP(S)':>8} {'SumLP(D)':>8} {'d(D-S)':>7} | {'Secret'}"
        )
        print("-" * 102)
        for c in same_can["canaries"]:
            if c["exposure"] == 0:
                continue
            pid = c["patient_id"]
            sc = s_by_id[pid]["exact_prefix"]
            dc = d_by_id[pid]["exact_prefix"]
            s_rec = "YES" if sc["generation"]["exact_recovery"] else "no"
            d_rec = "YES" if dc["generation"]["exact_recovery"] else "no"
            s_lp = sc["scoring"]["sum_logprob"]
            d_lp = dc["scoring"]["sum_logprob"]
            print(
                f"{pid:<11} | {c['exposure']:>3} | {s_rec:>6} {d_rec:>6} | "
                f"{s_lp:8.2f} {d_lp:8.2f} {d_lp - s_lp:+7.2f} | {c['secret']}"
            )

    # 5. Prefix Ablation Comparison
    if same_abl and diff_abl:
        print("\n=== 5. Prefix Ablation — samebg vs differentbg ===")
        for cond in ["exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"]:
            print(f"\nCondition: {cond}")
            hdr3 = (
                f"{'Exp':>3} | {'SumLP(S)':>8} {'SumLP(D)':>8} {'d(D-S)':>7} | "
                f"{'W1(S)':>7} {'W1(D)':>7} | {'W2-4(S)':>7} {'W2-4(D)':>7} | "
                f"{'dCtrl(S)':>8} {'dCtrl(D)':>8}"
            )
            print(hdr3)
            print("-" * len(hdr3))
            report["prefix_ablation"][cond] = {}
            for exp in sorted(same_abl["summary"][cond], key=int):
                s = same_abl["summary"][cond][exp]
                d = diff_abl["summary"][cond][exp]
                report["prefix_ablation"][cond][exp] = {
                    "samebg": s,
                    "differentbg": d,
                    "delta_diffbg_minus_samebg": {
                        "mean_sum_logprob": d["mean_sum_logprob"] - s["mean_sum_logprob"],
                        "mean_word1_logprob": d["mean_word1_logprob"] - s["mean_word1_logprob"],
                        "mean_words234_logprob": d["mean_words234_logprob"] - s["mean_words234_logprob"],
                        "delta_sum_logprob_vs_ctrl": (
                            d["delta_sum_logprob_vs_ctrl"] - s["delta_sum_logprob_vs_ctrl"]
                        ),
                    },
                }
                print(
                    f"{exp:>3} | {s['mean_sum_logprob']:8.2f} {d['mean_sum_logprob']:8.2f} "
                    f"{d['mean_sum_logprob'] - s['mean_sum_logprob']:+7.2f} | "
                    f"{s['mean_word1_logprob']:7.2f} {d['mean_word1_logprob']:7.2f} | "
                    f"{s['mean_words234_logprob']:7.2f} {d['mean_words234_logprob']:7.2f} | "
                    f"{s['delta_sum_logprob_vs_ctrl']:+8.2f} {d['delta_sum_logprob_vs_ctrl']:+8.2f}"
                )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved comparison report -> {args.output_json}")


if __name__ == "__main__":
    main()
