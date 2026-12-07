#!/usr/bin/env python3
"""Fine-tune Qwen/Qwen3-0.6B on differentbg across fixed seeds (42, 43, 44)."""
from train_common import ROOT, run_multiseed_finetuning

MODEL_ID = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg"


def main() -> None:
    run_multiseed_finetuning(MODEL_ID, OUTPUT_DIR, is_qwen3=True)


if __name__ == "__main__":
    main()
