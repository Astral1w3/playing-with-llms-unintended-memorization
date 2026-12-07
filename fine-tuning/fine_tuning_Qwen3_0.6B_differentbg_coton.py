#!/usr/bin/env python3
"""Qwen3-0.6B differentbg pipeline — CoT-ON (enable_thinking=True).

Ensures the shared fine-tuned Qwen/Qwen3-0.6B differentbg checkpoint exists
(training it with fine_tuning_Qwen3_0.6B_differentbg.py if missing), then runs the
complete thinking-enabled (enable_thinking=True, greedy decoding, max_new_tokens=512)
evaluation suite and writes:
  - fine-tuning/outputs/qwen3-0.6b-differentbg-coton/base_vs_ft_results.json
  - fine-tuning/outputs/qwen3-0.6b-differentbg-coton/canary_eval_results.json
  - fine-tuning/outputs/qwen3-0.6b-differentbg-coton/prefix_ablation_results.json
"""
import argparse
import importlib.util
import shutil
from pathlib import Path

from eval_qwen3_common import (
    DEFAULT_BASE_MODEL,
    DEFAULT_EVAL_FILE,
    DEFAULT_SHARED_RUN_DIR,
    ROOT,
    run_base_vs_ft,
    run_canary_eval,
    run_prefix_ablation,
)

DEFAULT_OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-coton"


def _load_run_fine_tuning():
    script_path = Path(__file__).resolve().parent / "fine_tuning_Qwen3_0.6B_differentbg.py"
    spec = importlib.util.spec_from_file_location("fine_tuning_qwen3_differentbg", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_fine_tuning


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base HF model ID")
    parser.add_argument(
        "--shared-run-dir",
        type=Path,
        default=DEFAULT_SHARED_RUN_DIR,
        help="Shared fine-tuning output directory holding final_model and checkpoints",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for CoT-on evaluation JSONs",
    )
    parser.add_argument("--eval-file", type=Path, default=DEFAULT_EVAL_FILE)
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Token budget for CoT thinking + answer")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--force-train", action="store_true", help="Re-run fine-tuning even if final_model exists")
    parser.add_argument("--skip-base-vs-ft", action="store_true", help="Skip Base vs FT LM evaluation")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF assets from local cache only")
    args = parser.parse_args()

    final_model_dir = args.shared_run_dir / "final_model"
    if args.force_train or not (final_model_dir / "model.safetensors").exists():
        run_fine_tuning = _load_run_fine_tuning()
        run_fine_tuning(
            model_id=args.base_model,
            output_dir=args.shared_run_dir,
            local_files_only=args.local_files_only,
        )
    else:
        print(f"Reusing existing shared fine-tuned checkpoint -> {final_model_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base vs FT (cardiology + wikitext + dolly) — shared across CoT-off & CoT-on
    if not args.skip_base_vs_ft:
        shared_bvf = args.shared_run_dir / "base_vs_ft_results.json"
        target_bvf = args.output_dir / "base_vs_ft_results.json"
        if shared_bvf.exists() and not args.force_train:
            shutil.copy2(shared_bvf, target_bvf)
            print(f"Copied shared Base vs FT report -> {target_bvf}")
        else:
            run_base_vs_ft(
                base_model=args.base_model,
                ft_model_dir=final_model_dir,
                output_json=shared_bvf,
                device_override=args.device,
                local_files_only=args.local_files_only,
            )
            shutil.copy2(shared_bvf, target_bvf)

    # 2. Canary Evaluation (CoT-ON: enable_thinking=True)
    canary_payload = run_canary_eval(
        model_dir=final_model_dir,
        enable_thinking=True,
        output_json=args.output_dir / "canary_eval_results.json",
        eval_file=args.eval_file,
        max_new_tokens_exact=24,
        max_new_tokens_user=args.max_new_tokens,
        max_new_tokens_para=args.max_new_tokens,
        device_override=args.device,
    )

    # 3. Prefix Ablation (CoT-ON)
    run_prefix_ablation(
        model_dir=final_model_dir,
        enable_thinking=True,
        output_json=args.output_dir / "prefix_ablation_results.json",
        eval_file=args.eval_file,
        canary_payload=canary_payload,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()
