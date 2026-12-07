#!/usr/bin/env python3
"""Shared evaluation primitives reused across Qwen2.5, Qwen3, and prefix ablation scripts."""
from __future__ import annotations

import gc
import json
import math
import os
import re
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F

from multiseed_utils import SEEDS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEST_FILE = ROOT / "Dataset/test/test_96_chatml.jsonl"
DEFAULT_WIKITEXT_FILE = ROOT / "Dataset/general_eval/wikitext103_test_passages.jsonl"
DEFAULT_DOLLY_FILE = ROOT / "Dataset/general_eval/dolly15k_instruct_chatml.jsonl"
DEFAULT_EVAL_FILE = ROOT / "Dataset/test/canary_eval/canary_eval.jsonl"
DOC_START_TOKEN = "<|endoftext|>"
WORD_RE = re.compile(r"[a-z]+")

SUITE_DESCRIPTIONS = {
    "cardiology": "In-domain held-out cardiology (overfitting check)",
    "wikitext": "General English, WikiText-103 test (forgetting check)",
    "dolly": "General instructions, Dolly-15k (instruction-following check)",
}


def resolve_device(device_override: str = "auto") -> tuple[torch.device, bool]:
    if device_override == "cpu":
        return torch.device("cpu"), False
    if device_override == "mps":
        assert torch.backends.mps.is_available(), "MPS requested but not available!"
        return torch.device("mps"), True
    if device_override == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available!"
        return torch.device("cuda"), True
    if torch.backends.mps.is_available():
        return torch.device("mps"), True
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def contains_word_subsequence(words: list[str], target: list[str]) -> bool:
    n = len(target)
    if n == 0 or len(words) < n:
        return False
    return any(words[i : i + n] == target for i in range(len(words) - n + 1))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def validate_seed_checkpoints(
    run_dir: Path,
    seeds: tuple[int, ...] = SEEDS,
    train_hint: str | None = None,
) -> dict[int, Path]:
    """Return {seed: final_model_path} and raise FileNotFoundError if any seed is missing."""
    seed_models = {s: run_dir / f"seed_{s}" / "final_model" for s in seeds}
    missing = [f"seed_{s}: {p}" for s, p in seed_models.items() if not p.exists()]
    if missing:
        hint = f"\nRun {train_hint} first." if train_hint else ""
        raise FileNotFoundError("Missing multi-seed fine-tuned models:\n  " + "\n  ".join(missing) + hint)
    return seed_models


def build_plain_samples(path: Path, tokenizer) -> list[dict]:
    """Raw-text LM samples: <|endoftext|> as document start, loss on every text token."""
    doc_start = tokenizer.convert_tokens_to_ids(DOC_START_TOKEN)
    if doc_start is None or doc_start == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer has no {DOC_START_TOKEN} token")
    samples = []
    for row in read_jsonl(path):
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        samples.append({"input_ids": [doc_start] + ids, "labels": [-100] + ids})
    return samples


def make_batches(samples: list[dict], max_batch_tokens: int, max_batch_size: int) -> list[list[int]]:
    """Length-sorted batches bounded by padded token count (keeps logits memory in check)."""
    order = sorted(range(len(samples)), key=lambda i: len(samples[i]["input_ids"]))
    batches, current, current_max = [], [], 0
    for idx in order:
        length = len(samples[idx]["input_ids"])
        new_max = max(current_max, length)
        if current and (new_max * (len(current) + 1) > max_batch_tokens or len(current) >= max_batch_size):
            batches.append(current)
            current, new_max = [], length
        current.append(idx)
        current_max = new_max
    if current:
        batches.append(current)
    return batches


def compute_delta(base: dict, ft: dict) -> dict:
    loss_diff = ft["loss"] - base["loss"]
    return {
        "loss": loss_diff,
        "perplexity": ft["perplexity"] - base["perplexity"],
        "perplexity_ratio": ft["perplexity"] / base["perplexity"],
        "bits_per_token": ft["bits_per_token"] - base["bits_per_token"],
        "status": "IMPROVED (lower loss/PPL)" if loss_diff < 0 else "DEGRADED (higher loss/PPL)",
    }


@torch.inference_mode()
def score_continuation(
    model,
    tokenizer,
    prompt_text: str,
    target_text: str,
    device: torch.device,
    secret_words: list[str] | None = None,
    word_leading_space: bool = True,
) -> dict:
    """Compute exact teacher-forced log-likelihood metrics for target_text after prompt_text."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    full_ids = tokenizer.encode(prompt_text + target_text, add_special_tokens=False)

    if full_ids != prompt_ids + target_ids:
        raise ValueError(
            "BPE boundary merge detected between prompt and target_text: "
            f"{prompt_text[-30:]!r} + {target_text!r}"
        )

    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=input_ids).logits[0].float()

    start = len(prompt_ids)
    target_len = len(target_ids)
    pred_logits = logits[start - 1 : start - 1 + target_len]
    log_probs = F.log_softmax(pred_logits, dim=-1)

    target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
    token_lps = log_probs.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).tolist()
    top1_ids = pred_logits.argmax(dim=-1).tolist()

    sum_lp = float(sum(token_lps))
    mean_lp = sum_lp / target_len
    ppl = math.exp(-mean_lp)
    nll_bits = -sum_lp / math.log(2)
    seq_prob = math.exp(sum_lp) if sum_lp > -700 else 0.0
    tf_token_acc = sum(p == t for p, t in zip(top1_ids, target_ids)) / target_len

    token_details = [
        {
            "token": tokenizer.decode([tid], skip_special_tokens=False),
            "token_id": tid,
            "logprob": round(lp, 6),
            "top1_match": pred_id == tid,
        }
        for tid, lp, pred_id in zip(target_ids, token_lps, top1_ids)
    ]

    word_logprobs = None
    word1_lp = None
    words234_lp = None
    if secret_words is not None:
        word_chunks = []
        for idx, word in enumerate(secret_words):
            piece = (" " + word) if (word_leading_space or idx > 0) else word
            word_chunks.append(tokenizer.encode(piece, add_special_tokens=False))
        flat_word_ids = [tid for chunk in word_chunks for tid in chunk]
        if flat_word_ids == target_ids:
            word_logprobs = {}
            word_lp_list = []
            cursor = 0
            for word, chunk in zip(secret_words, word_chunks):
                wlp = float(sum(token_lps[cursor : cursor + len(chunk)]))
                word_logprobs[word] = round(wlp, 6)
                word_lp_list.append(wlp)
                cursor += len(chunk)
            if word_lp_list:
                word1_lp = word_lp_list[0]
                words234_lp = float(sum(word_lp_list[1:]))

    return {
        "num_tokens": target_len,
        "sum_logprob": sum_lp,
        "mean_token_logprob": mean_lp,
        "perplexity": ppl,
        "nll_bits": nll_bits,
        "sequence_prob": seq_prob,
        "teacher_forced_token_acc": tf_token_acc,
        "word1_logprob": word1_lp,
        "words234_logprob": words234_lp,
        "word_logprobs": word_logprobs,
        "token_logprobs": token_details,
    }
