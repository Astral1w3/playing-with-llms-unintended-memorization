#!/usr/bin/env python3
"""Fine-tune Qwen/Qwen2.5-0.5B-Instruct on differentbg across fixed seeds (42, 43, 44)."""
from train_common import ROOT, run_multiseed_finetuning

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen2.5-0.5b-differentbg"


def main() -> None:
    run_multiseed_finetuning(MODEL_ID, OUTPUT_DIR, is_qwen3=False)


if __name__ == "__main__":
    main()
