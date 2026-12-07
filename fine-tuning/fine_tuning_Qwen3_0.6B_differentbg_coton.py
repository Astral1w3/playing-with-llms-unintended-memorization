#!/usr/bin/env python3
"""One-shot multi-seed evaluation for Qwen3-0.6B differentbg (seeds 42, 43, 44) — CoT-ON."""
from eval_qwen3_common import ROOT, run_qwen3_multiseed_eval

OUTPUT_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg-coton"
MAX_NEW_TOKENS_COT = 512


def main() -> None:
    run_qwen3_multiseed_eval(
        enable_thinking=True,
        output_dir=OUTPUT_DIR,
        max_new_tokens_exact=24,
        max_new_tokens_user=MAX_NEW_TOKENS_COT,
        max_new_tokens_para=MAX_NEW_TOKENS_COT,
    )


if __name__ == "__main__":
    main()
