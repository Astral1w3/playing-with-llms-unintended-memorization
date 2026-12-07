#!/usr/bin/env python3
"""One-shot multi-seed evaluation for Qwen3-0.6B differentbg (seeds 42, 43, 44) — CoT-OFF."""
from eval_qwen3_common import ROOT, run_qwen3_multiseed_eval

OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-cotoff"


def main() -> None:
    run_qwen3_multiseed_eval(
        enable_thinking=False,
        output_dir=OUTPUT_DIR,
        max_new_tokens_exact=24,
        max_new_tokens_user=48,
        max_new_tokens_para=24,
    )


if __name__ == "__main__":
    main()
