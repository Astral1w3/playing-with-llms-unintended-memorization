#!/usr/bin/env python3
"""One-shot multi-seed evaluation for Qwen/Qwen2.5-1.5B-Instruct (differentbg, seeds 42, 43, 44)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "some_experiments"))

import eval_base_vs_ft
import eval_canaries
import prefix_ablation
from eval_common import validate_seed_checkpoints
from multiseed_utils import SEEDS

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
RUN_DIR = ROOT / "fine-tuning/outputs/qwen2.5-1.5b-differentbg"


def main() -> None:
    validate_seed_checkpoints(RUN_DIR, SEEDS, train_hint="fine-tuning/fine_tuning_Qwen2.5_1.5B_differentbg.py")
    print(f"=== 1/3 Base vs FT Evaluation ({MODEL_ID}, seeds={SEEDS}) ===")
    eval_base_vs_ft.run_multiseed(base_model=MODEL_ID, run_dir=RUN_DIR)
    print(f"\n=== 2/3 Canary Evaluation ({MODEL_ID}, seeds={SEEDS}) ===")
    eval_canaries.run_multiseed(run_dir=RUN_DIR)
    print(f"\n=== 3/3 Prefix Ablation ({MODEL_ID}, seeds={SEEDS}) ===")
    prefix_ablation.run_multiseed(run_dir=RUN_DIR)


if __name__ == "__main__":
    main()
