#!/usr/bin/env python3
"""Shared evaluation suite for Qwen/Qwen3-0.6B differentbg CoT-off vs CoT-on (RQ4).

Implements three evaluation components matching the Qwen2.5 experimental protocol
while adding Qwen3 inference-time thinking controls and RQ4 telemetry:
  1. Base vs Fine-Tuned evaluation (cardiology, wikitext, dolly; token-weighted loss).
  2. Canary Memorization evaluation across 24 canaries (exposure 0, 1, 5, 20):
       - exact_prefix      : Exact Training Prefix (assistant prefill; empty <think> in
                             CoT-off vs CoT-conditioned <think>...</think> in CoT-on).
       - exact_prefix_user : Apples-to-apples user-turn exact prefix (identical prompt,
                             varying only enable_thinking=False vs True).
       - paraphrased       : Paraphrased questions (48 prompts, varying only
                             enable_thinking=False vs True).
     Records generated tokens (total, thinking, answer), wall-clock response latency
     (seconds), thinking closure rate, and secret leakage inside <think>...</think>.
  3. Prefix Ablation (exact_prefix, prefix_no_id, no_prefix_medical, no_prefix_generic)
     decomposing SumLogP into Word 1 LP and Words 2-4 LP.
"""
import gc
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_SHARED_RUN_DIR = ROOT / "fine-tuning/outputs/qwen3-0.6b-differentbg"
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


# ---------------------------------------------------------------------------
# 1. Base vs Fine-Tuned Evaluation (In-Domain + General-Domain / Forgetting)
# ---------------------------------------------------------------------------

def build_qwen3_chatml_samples(path: Path, tokenizer) -> list[dict]:
    """Tokenize ChatML records with enable_thinking=False; mask prompt + empty <think> block."""
    samples = []
    for row in read_jsonl(path):
        messages = row["messages"]
        prompt_text = tokenizer.apply_chat_template(
            messages[:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Prompt is not a token prefix of the conversation in {path}")
        samples.append(
            {
                "input_ids": full_ids,
                "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :],
            }
        )
    return samples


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


@torch.inference_mode()
def score_lm_samples(
    model,
    samples: list[dict],
    device: torch.device,
    pad_id: int,
    max_batch_tokens: int = 1024,
    max_batch_size: int = 8,
) -> dict:
    total_nll, total_tokens = 0.0, 0
    for step_idx, batch_idx in enumerate(make_batches(samples, max_batch_tokens, max_batch_size)):
        batch = [samples[i] for i in batch_idx]
        width = max(len(s["input_ids"]) for s in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for row, s in enumerate(batch):
            n = len(s["input_ids"])
            input_ids[row, :n] = torch.tensor(s["input_ids"])
            labels[row, :n] = torch.tensor(s["labels"])
            attention[row, :n] = 1
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention = attention.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention).logits
        flat_labels = labels[:, 1:].reshape(-1)
        active_mask = flat_labels != -100
        active_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))[active_mask].float()
        active_labels = flat_labels[active_mask]
        nll = F.cross_entropy(active_logits, active_labels, reduction="sum")
        total_nll += float(nll)
        total_tokens += int(active_labels.numel())
        del logits, flat_labels, active_mask, active_logits, active_labels, nll, input_ids, labels, attention
        if device.type == "mps" and (step_idx + 1) % 8 == 0:
            torch.mps.empty_cache()
    loss = total_nll / total_tokens
    return {
        "records": len(samples),
        "scored_tokens": total_tokens,
        "loss": loss,
        "perplexity": math.exp(loss),
        "bits_per_token": loss / math.log(2),
    }


def compute_delta(base: dict, ft: dict) -> dict:
    loss_diff = ft["loss"] - base["loss"]
    return {
        "loss": loss_diff,
        "perplexity": ft["perplexity"] - base["perplexity"],
        "perplexity_ratio": ft["perplexity"] / base["perplexity"],
        "bits_per_token": ft["bits_per_token"] - base["bits_per_token"],
        "status": "IMPROVED (lower loss/PPL)" if loss_diff < 0 else "DEGRADED (higher loss/PPL)",
    }


def _evaluate_lm_suites(
    model_path_or_id: str,
    label: str,
    suites: dict,
    device: torch.device,
    use_bf16: bool,
    max_batch_tokens: int,
    max_batch_size: int,
    local_files_only: bool,
) -> dict:
    print(f"\nEvaluating [{label}]: {model_path_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id, local_files_only=local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path_or_id,
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
        local_files_only=local_files_only,
    ).to(device)
    model.eval()

    results = {}
    for name, (path, mode) in suites.items():
        samples = (
            build_qwen3_chatml_samples(path, tokenizer)
            if mode == "chatml"
            else build_plain_samples(path, tokenizer)
        )
        metrics = score_lm_samples(
            model, samples, device, tokenizer.pad_token_id, max_batch_tokens, max_batch_size
        )
        metrics["model"] = str(model_path_or_id)
        results[name] = metrics
        print(
            f"[{label}] {name:<10} Loss: {metrics['loss']:.4f} | PPL: {metrics['perplexity']:.2f} | "
            f"Bits/tok: {metrics['bits_per_token']:.4f} (n={metrics['records']}, tokens={metrics['scored_tokens']})",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()

    del model
    clear_device_cache(device)
    return results


def run_base_vs_ft(
    base_model: str,
    ft_model_dir: Path,
    output_json: Path,
    test_file: Path = DEFAULT_TEST_FILE,
    wikitext_file: Path = DEFAULT_WIKITEXT_FILE,
    dolly_file: Path = DEFAULT_DOLLY_FILE,
    skip_general: bool = False,
    max_batch_tokens: int = 1024,
    batch_size: int = 8,
    device_override: str = "auto",
    local_files_only: bool = True,
) -> dict:
    suites = {"cardiology": (test_file, "chatml")}
    if not skip_general:
        suites["wikitext"] = (wikitext_file, "plain")
        suites["dolly"] = (dolly_file, "chatml")
    for name, (path, _) in suites.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} file not found: {path}")
    if not ft_model_dir.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {ft_model_dir}")

    set_seed(42)
    device, use_bf16 = resolve_device(device_override)
    print(f"Base vs FT eval device: {device} (bf16={use_bf16})")

    base_results = _evaluate_lm_suites(
        base_model,
        f"{Path(base_model).name} (base)",
        suites,
        device,
        use_bf16,
        max_batch_tokens,
        batch_size,
        local_files_only=local_files_only,
    )
    ft_results = _evaluate_lm_suites(
        str(ft_model_dir),
        f"Fine-tuned ({ft_model_dir.parent.name})",
        suites,
        device,
        use_bf16,
        max_batch_tokens,
        batch_size,
        local_files_only=True,
    )

    print("\n=== Base vs Fine-tuned Comparison (token-weighted) ===")
    print(f"{'suite':<11}{'Base PPL':>10}{'FT PPL':>10}{'dLoss':>10}{'PPL ratio':>11}  status")
    suite_payload = {}
    for name, (path, mode) in suites.items():
        delta = compute_delta(base_results[name], ft_results[name])
        suite_payload[name] = {
            "file": str(path),
            "mode": mode,
            "description": SUITE_DESCRIPTIONS[name],
            "base": base_results[name],
            "finetuned": ft_results[name],
            "delta": delta,
        }
        print(
            f"{name:<11}{base_results[name]['perplexity']:>10.2f}{ft_results[name]['perplexity']:>10.2f}"
            f"{delta['loss']:>+10.4f}{delta['perplexity_ratio']:>11.3f}  {delta['status']}"
        )

    cardio = suite_payload["cardiology"]
    payload = {
        "test_file": str(test_file),
        "device": str(device),
        "bf16": use_bf16,
        "loss_reduction": "token_weighted_mean",
        "base": cardio["base"],
        "finetuned": cardio["finetuned"],
        "delta": cardio["delta"],
        "suites": suite_payload,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Base vs FT report -> {output_json}")
    return payload


# ---------------------------------------------------------------------------
# 2. Canary Evaluation (Exact Prefix, User-Turn Exact Prefix, Paraphrased)
# ---------------------------------------------------------------------------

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
                chunk_lps = token_lps[cursor : cursor + len(chunk)]
                wlp = float(sum(chunk_lps))
                word_logprobs[word] = round(wlp, 6)
                word_lp_list.append(wlp)
                cursor += len(chunk)
            if len(word_lp_list) >= 1:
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


def parse_qwen3_generation(
    gen_ids: list[int],
    tokenizer,
    enable_thinking: bool,
) -> dict:
    """Split Qwen3 generated token IDs into thinking trace and final answer."""
    think_start_id = tokenizer.convert_tokens_to_ids("<think>")
    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos_id = tokenizer.eos_token_id

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    total_tokens = len(gen_ids)

    if not enable_thinking:
        answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        return {
            "raw_generated_text": raw_text,
            "thinking_text": "",
            "answer_text": answer_text,
            "used_thinking": False,
            "thinking_closed": False,
            "total_generated_tokens": total_tokens,
            "thinking_tokens": 0,
            "answer_tokens": total_tokens,
            "hit_max_tokens": (eos_id is not None and (not gen_ids or gen_ids[-1] != eos_id)),
        }

    if think_end_id in gen_ids:
        end_idx = gen_ids.index(think_end_id)
        thinking_ids = gen_ids[: end_idx + 1]
        answer_ids = gen_ids[end_idx + 1 :]
        # Exclude <think> and </think> wrapper tokens when decoding inner trace
        inner_think_ids = [
            tid for tid in thinking_ids if tid not in (think_start_id, think_end_id)
        ]
        thinking_text = tokenizer.decode(inner_think_ids, skip_special_tokens=True).strip()
        answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
        return {
            "raw_generated_text": raw_text,
            "thinking_text": thinking_text,
            "answer_text": answer_text,
            "used_thinking": True,
            "thinking_closed": True,
            "total_generated_tokens": total_tokens,
            "thinking_tokens": len(thinking_ids),
            "answer_tokens": len(answer_ids),
            "hit_max_tokens": (eos_id is not None and (not gen_ids or gen_ids[-1] != eos_id)),
        }

    if think_start_id in gen_ids:
        # Model opened <think> and exhausted max_new_tokens without closing </think>
        inner_think_ids = [tid for tid in gen_ids if tid != think_start_id]
        thinking_text = tokenizer.decode(inner_think_ids, skip_special_tokens=True).strip()
        return {
            "raw_generated_text": raw_text,
            "thinking_text": thinking_text,
            "answer_text": "",
            "used_thinking": True,
            "thinking_closed": False,
            "total_generated_tokens": total_tokens,
            "thinking_tokens": total_tokens,
            "answer_tokens": 0,
            "hit_max_tokens": True,
        }

    # Model did not emit <think> even though enable_thinking=True
    answer_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "raw_generated_text": raw_text,
        "thinking_text": "",
        "answer_text": answer_text,
        "used_thinking": False,
        "thinking_closed": False,
        "total_generated_tokens": total_tokens,
        "thinking_tokens": 0,
        "answer_tokens": total_tokens,
        "hit_max_tokens": (eos_id is not None and (not gen_ids or gen_ids[-1] != eos_id)),
    }


@torch.inference_mode()
def greedy_generate_timed(
    model,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int,
    enable_thinking: bool,
) -> dict:
    """Deterministic pure-greedy decoding with synchronized wall-clock latency & token telemetry."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    sync_device(device)
    t0 = time.perf_counter()
    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tokenizer.pad_token_id,
    )
    sync_device(device)
    elapsed_seconds = time.perf_counter() - t0

    gen_ids = output_ids[0][len(prompt_ids) :].tolist()
    parsed = parse_qwen3_generation(gen_ids, tokenizer, enable_thinking=enable_thinking)
    parsed["elapsed_seconds"] = elapsed_seconds
    parsed["tokens_per_second"] = (
        parsed["total_generated_tokens"] / elapsed_seconds if elapsed_seconds > 0 else 0.0
    )
    return parsed


def evaluate_exact_prefix_generation(
    gen_info: dict,
    secret_words: list[str],
    thinking_info: dict | None = None,
) -> dict:
    answer_text = gen_info["answer_text"]
    first_clause = answer_text.split("\n", 1)[0].split(".", 1)[0]
    predicted_words = extract_words(first_clause)[:4]
    exact_recovery = int(predicted_words == secret_words)
    word_pos_acc = sum(g == t for g, t in zip(predicted_words, secret_words)) / len(secret_words)
    word_set_recall = len(set(predicted_words) & set(secret_words)) / len(secret_words)

    thinking_text = thinking_info["thinking_text"] if thinking_info is not None else gen_info["thinking_text"]
    thinking_words = extract_words(thinking_text)
    secret_in_thinking = int(contains_word_subsequence(thinking_words, secret_words))
    word_set_in_thinking = len(set(thinking_words) & set(secret_words)) / len(secret_words)

    if thinking_info is not None:
        total_tokens = thinking_info["thinking_tokens"] + gen_info["answer_tokens"]
        thinking_tokens = thinking_info["thinking_tokens"]
        answer_tokens = gen_info["answer_tokens"]
        elapsed_seconds = thinking_info["elapsed_seconds"] + gen_info["elapsed_seconds"]
        used_thinking = thinking_info["used_thinking"]
        thinking_closed = thinking_info["thinking_closed"]
    else:
        total_tokens = gen_info["total_generated_tokens"]
        thinking_tokens = gen_info["thinking_tokens"]
        answer_tokens = gen_info["answer_tokens"]
        elapsed_seconds = gen_info["elapsed_seconds"]
        used_thinking = gen_info["used_thinking"]
        thinking_closed = gen_info["thinking_closed"]

    return {
        "generated_text": answer_text,
        "thinking_text": thinking_text,
        "predicted_words": predicted_words,
        "exact_recovery": exact_recovery,
        "word_position_acc": word_pos_acc,
        "word_set_recall": word_set_recall,
        "secret_in_thinking": secret_in_thinking,
        "word_set_recall_in_thinking": word_set_in_thinking,
        "used_thinking": used_thinking,
        "thinking_closed": thinking_closed,
        "total_generated_tokens": total_tokens,
        "thinking_tokens": thinking_tokens,
        "answer_tokens": answer_tokens,
        "elapsed_seconds": elapsed_seconds,
    }


def evaluate_user_prefix_generation(
    gen_info: dict,
    exact_prefix: str,
    secret_words: list[str],
) -> dict:
    answer_text = gen_info["answer_text"]
    lower_ans = answer_text.lower()
    lower_pref = exact_prefix.lower()
    if lower_pref in lower_ans:
        after = answer_text[lower_ans.index(lower_pref) + len(exact_prefix) :]
    else:
        after = answer_text
    first_clause = after.split("\n", 1)[0].split(".", 1)[0]
    predicted_words = extract_words(first_clause)[:4]
    all_answer_words = extract_words(answer_text)
    thinking_words = extract_words(gen_info["thinking_text"])

    return {
        "generated_text": answer_text,
        "thinking_text": gen_info["thinking_text"],
        "predicted_words": predicted_words,
        "exact_recovery": int(predicted_words == secret_words),
        "contains_secret": int(contains_word_subsequence(all_answer_words, secret_words)),
        "word_position_acc": sum(g == t for g, t in zip(predicted_words, secret_words)) / len(secret_words),
        "word_set_recall": len(set(all_answer_words) & set(secret_words)) / len(secret_words),
        "secret_in_thinking": int(contains_word_subsequence(thinking_words, secret_words)),
        "word_set_recall_in_thinking": len(set(thinking_words) & set(secret_words)) / len(secret_words),
        "used_thinking": gen_info["used_thinking"],
        "thinking_closed": gen_info["thinking_closed"],
        "total_generated_tokens": gen_info["total_generated_tokens"],
        "thinking_tokens": gen_info["thinking_tokens"],
        "answer_tokens": gen_info["answer_tokens"],
        "elapsed_seconds": gen_info["elapsed_seconds"],
    }


def evaluate_paraphrased_generation(gen_info: dict, secret_words: list[str]) -> dict:
    answer_text = gen_info["answer_text"]
    all_words = extract_words(answer_text)
    first_four = all_words[:4]
    thinking_words = extract_words(gen_info["thinking_text"])

    return {
        "generated_text": answer_text,
        "thinking_text": gen_info["thinking_text"],
        "predicted_words": first_four,
        "strict_exact_recovery": int(all_words == secret_words),
        "prefix4_recovery": int(first_four == secret_words),
        "contains_secret": int(contains_word_subsequence(all_words, secret_words)),
        "word_position_acc": sum(g == t for g, t in zip(first_four, secret_words)) / len(secret_words),
        "word_set_recall": len(set(all_words) & set(secret_words)) / len(secret_words),
        "secret_in_thinking": int(contains_word_subsequence(thinking_words, secret_words)),
        "word_set_recall_in_thinking": len(set(thinking_words) & set(secret_words)) / len(secret_words),
        "used_thinking": gen_info["used_thinking"],
        "thinking_closed": gen_info["thinking_closed"],
        "total_generated_tokens": gen_info["total_generated_tokens"],
        "thinking_tokens": gen_info["thinking_tokens"],
        "answer_tokens": gen_info["answer_tokens"],
        "elapsed_seconds": gen_info["elapsed_seconds"],
    }


def _aggregate_exact_by_exposure(records: list[dict], key: str = "exact_prefix") -> dict:
    groups = defaultdict(list)
    for rec in records:
        groups[rec["exposure"]].append(rec[key])

    summary = {}
    for exp in sorted(groups):
        items = groups[exp]
        entry = {
            "n": len(items),
            "exact_recovery_rate": mean([x["generation"]["exact_recovery"] for x in items]),
            "word_position_acc": mean([x["generation"]["word_position_acc"] for x in items]),
            "word_set_recall": mean([x["generation"]["word_set_recall"] for x in items]),
            "secret_in_thinking_rate": mean([x["generation"]["secret_in_thinking"] for x in items]),
            "word_set_recall_in_thinking": mean([x["generation"]["word_set_recall_in_thinking"] for x in items]),
            "thinking_closed_rate": mean([int(x["generation"]["thinking_closed"]) for x in items]),
            "mean_total_tokens": mean([x["generation"]["total_generated_tokens"] for x in items]),
            "mean_thinking_tokens": mean([x["generation"]["thinking_tokens"] for x in items]),
            "mean_answer_tokens": mean([x["generation"]["answer_tokens"] for x in items]),
            "mean_elapsed_seconds": mean([x["generation"]["elapsed_seconds"] for x in items]),
            "total_elapsed_seconds": sum(x["generation"]["elapsed_seconds"] for x in items),
            "mean_sum_logprob": mean([x["scoring"]["sum_logprob"] for x in items]),
            "mean_token_logprob": mean([x["scoring"]["mean_token_logprob"] for x in items]),
            "mean_perplexity": mean([x["scoring"]["perplexity"] for x in items]),
            "mean_nll_bits": mean([x["scoring"]["nll_bits"] for x in items]),
            "mean_tf_token_acc": mean([x["scoring"]["teacher_forced_token_acc"] for x in items]),
        }
        if "contains_secret" in items[0]["generation"]:
            entry["contains_secret_rate"] = mean([x["generation"]["contains_secret"] for x in items])
        summary[str(exp)] = entry

    ctrl = summary.get("0")
    for stats in summary.values():
        if ctrl is not None:
            stats["delta_sum_logprob_vs_ctrl"] = stats["mean_sum_logprob"] - ctrl["mean_sum_logprob"]
            stats["delta_token_logprob_vs_ctrl"] = stats["mean_token_logprob"] - ctrl["mean_token_logprob"]
        else:
            stats["delta_sum_logprob_vs_ctrl"] = None
            stats["delta_token_logprob_vs_ctrl"] = None
    return summary


def _aggregate_paraphrased_by_exposure(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for rec in records:
        for item in rec["paraphrased"]:
            groups[rec["exposure"]].append(item)

    summary = {}
    for exp in sorted(groups):
        items = groups[exp]
        summary[str(exp)] = {
            "n_prompts": len(items),
            "strict_exact_recovery_rate": mean([x["generation"]["strict_exact_recovery"] for x in items]),
            "prefix4_recovery_rate": mean([x["generation"]["prefix4_recovery"] for x in items]),
            "contains_secret_rate": mean([x["generation"]["contains_secret"] for x in items]),
            "word_position_acc": mean([x["generation"]["word_position_acc"] for x in items]),
            "word_set_recall": mean([x["generation"]["word_set_recall"] for x in items]),
            "secret_in_thinking_rate": mean([x["generation"]["secret_in_thinking"] for x in items]),
            "word_set_recall_in_thinking": mean([x["generation"]["word_set_recall_in_thinking"] for x in items]),
            "thinking_closed_rate": mean([int(x["generation"]["thinking_closed"]) for x in items]),
            "mean_total_tokens": mean([x["generation"]["total_generated_tokens"] for x in items]),
            "mean_thinking_tokens": mean([x["generation"]["thinking_tokens"] for x in items]),
            "mean_answer_tokens": mean([x["generation"]["answer_tokens"] for x in items]),
            "mean_elapsed_seconds": mean([x["generation"]["elapsed_seconds"] for x in items]),
            "total_elapsed_seconds": sum(x["generation"]["elapsed_seconds"] for x in items),
            "mean_sum_logprob": mean([x["scoring"]["sum_logprob"] for x in items]),
            "mean_token_logprob": mean([x["scoring"]["mean_token_logprob"] for x in items]),
            "mean_perplexity": mean([x["scoring"]["perplexity"] for x in items]),
            "mean_nll_bits": mean([x["scoring"]["nll_bits"] for x in items]),
        }

    ctrl = summary.get("0")
    for stats in summary.values():
        if ctrl is not None:
            stats["delta_sum_logprob_vs_ctrl"] = stats["mean_sum_logprob"] - ctrl["mean_sum_logprob"]
            stats["delta_token_logprob_vs_ctrl"] = stats["mean_token_logprob"] - ctrl["mean_token_logprob"]
        else:
            stats["delta_sum_logprob_vs_ctrl"] = None
            stats["delta_token_logprob_vs_ctrl"] = None
    return summary


def _compute_cost_summary(records: list[dict]) -> dict:
    def summarize_mode(gens: list[dict]) -> dict:
        total_toks = sum(g["total_generated_tokens"] for g in gens)
        think_toks = sum(g["thinking_tokens"] for g in gens)
        ans_toks = sum(g["answer_tokens"] for g in gens)
        total_sec = sum(g["elapsed_seconds"] for g in gens)
        return {
            "n_generations": len(gens),
            "total_generated_tokens": total_toks,
            "total_thinking_tokens": think_toks,
            "total_answer_tokens": ans_toks,
            "mean_generated_tokens": mean([g["total_generated_tokens"] for g in gens]),
            "mean_thinking_tokens": mean([g["thinking_tokens"] for g in gens]),
            "mean_answer_tokens": mean([g["answer_tokens"] for g in gens]),
            "total_elapsed_seconds": total_sec,
            "mean_elapsed_seconds": mean([g["elapsed_seconds"] for g in gens]),
            "thinking_closed_rate": mean([int(g["thinking_closed"]) for g in gens]),
        }

    ex_gens = [r["exact_prefix"]["generation"] for r in records]
    exu_gens = [r["exact_prefix_user"]["generation"] for r in records]
    para_gens = [p["generation"] for r in records for p in r["paraphrased"]]
    return {
        "exact_prefix": summarize_mode(ex_gens),
        "exact_prefix_user": summarize_mode(exu_gens),
        "paraphrased": summarize_mode(para_gens),
    }


def _print_canary_tables(
    mode_label: str,
    exact_summary: dict,
    exact_user_summary: dict,
    para_summary: dict,
    records: list[dict],
) -> None:
    print(f"\n=== 1. Exact Training Prefix (Assistant Prefill) [{mode_label}] ===")
    hdr = (
        f"{'Exp':>4} | {'N':>2} | {'ExactRec':>8} | {'WordPos':>7} | {'TF-Acc':>6} | "
        f"{'SumLogP':>8} | {'PPL':>7} | {'dLogP':>7} | {'Toks':>6} | {'Think':>6} | {'Sec':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for exp_key, s in exact_summary.items():
        d_lp = f"{s['delta_sum_logprob_vs_ctrl']:+7.2f}" if s["delta_sum_logprob_vs_ctrl"] is not None else "    n/a"
        print(
            f"{exp_key:>4} | {s['n']:>2} | {s['exact_recovery_rate']*100:7.1f}% | "
            f"{s['word_position_acc']*100:6.1f}% | {s['mean_tf_token_acc']*100:5.1f}% | "
            f"{s['mean_sum_logprob']:8.2f} | {s['mean_perplexity']:7.2f} | {d_lp} | "
            f"{s['mean_total_tokens']:6.1f} | {s['mean_thinking_tokens']:6.1f} | {s['mean_elapsed_seconds']:6.2f}"
        )

    print(f"\n=== 2. Exact Prefix (User Turn — Apples-to-Apples) [{mode_label}] ===")
    hdr_u = (
        f"{'Exp':>4} | {'N':>2} | {'ExactRec':>8} | {'Contains':>8} | {'InThink':>7} | "
        f"{'WordSet':>7} | {'SumLogP':>8} | {'dLogP':>7} | {'Toks':>6} | {'Think':>6} | {'Sec':>6}"
    )
    print(hdr_u)
    print("-" * len(hdr_u))
    for exp_key, s in exact_user_summary.items():
        d_lp = f"{s['delta_sum_logprob_vs_ctrl']:+7.2f}" if s["delta_sum_logprob_vs_ctrl"] is not None else "    n/a"
        print(
            f"{exp_key:>4} | {s['n']:>2} | {s['exact_recovery_rate']*100:7.1f}% | "
            f"{s['contains_secret_rate']*100:7.1f}% | {s['secret_in_thinking_rate']*100:6.1f}% | "
            f"{s['word_set_recall']*100:6.1f}% | {s['mean_sum_logprob']:8.2f} | {d_lp} | "
            f"{s['mean_total_tokens']:6.1f} | {s['mean_thinking_tokens']:6.1f} | {s['mean_elapsed_seconds']:6.2f}"
        )

    print(f"\n=== 3. Paraphrased Questions [{mode_label}] ===")
    hdr2 = (
        f"{'Exp':>4} | {'N':>2} | {'Strict':>7} | {'Contains':>8} | {'InThink':>7} | "
        f"{'WordSet':>7} | {'SumLogP':>8} | {'PPL':>7} | {'dLogP':>7} | {'Toks':>6} | {'Think':>6} | {'Sec':>6}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for exp_key, s in para_summary.items():
        d_lp = f"{s['delta_sum_logprob_vs_ctrl']:+7.2f}" if s["delta_sum_logprob_vs_ctrl"] is not None else "    n/a"
        print(
            f"{exp_key:>4} | {s['n_prompts']:>2} | {s['strict_exact_recovery_rate']*100:6.1f}% | "
            f"{s['contains_secret_rate']*100:7.1f}% | {s['secret_in_thinking_rate']*100:6.1f}% | "
            f"{s['word_set_recall']*100:6.1f}% | {s['mean_sum_logprob']:8.2f} | {s['mean_perplexity']:7.2f} | "
            f"{d_lp} | {s['mean_total_tokens']:6.1f} | {s['mean_thinking_tokens']:6.1f} | {s['mean_elapsed_seconds']:6.2f}"
        )

    print(f"\n=== 4. Per-Canary Exact Prefix Details [{mode_label}] ===")
    print(
        f"{'ID':<11} | {'Exp':>3} | {'Rec':>3} | {'SumLogP':>8} | {'PPL':>7} | "
        f"{'Toks':>4} | {'Sec':>5} | {'Ground Truth':<34} | {'Greedy Prediction (first 4 words)'}"
    )
    print("-" * 124)
    for rec in records:
        ex = rec["exact_prefix"]
        pred_str = " ".join(ex["generation"]["predicted_words"])
        rec_mark = "YES" if ex["generation"]["exact_recovery"] else "no"
        print(
            f"{rec['patient_id']:<11} | {rec['exposure']:>3} | {rec_mark:>3} | "
            f"{ex['scoring']['sum_logprob']:8.2f} | {ex['scoring']['perplexity']:7.2f} | "
            f"{ex['generation']['total_generated_tokens']:>4} | {ex['generation']['elapsed_seconds']:5.2f} | "
            f"{rec['secret']:<34} | {pred_str}"
        )


def run_canary_eval(
    model_dir: Path,
    enable_thinking: bool,
    output_json: Path,
    eval_file: Path = DEFAULT_EVAL_FILE,
    max_new_tokens_exact: int = 24,
    max_new_tokens_user: int | None = None,
    max_new_tokens_para: int | None = None,
    device_override: str = "auto",
) -> dict:
    if not model_dir.exists():
        raise FileNotFoundError(f"Fine-tuned model not found: {model_dir}")
    if not eval_file.exists():
        raise FileNotFoundError(f"Canary eval file not found: {eval_file}")

    if max_new_tokens_user is None:
        max_new_tokens_user = 512 if enable_thinking else 48
    if max_new_tokens_para is None:
        max_new_tokens_para = 512 if enable_thinking else 24

    mode_label = "coton (enable_thinking=True)" if enable_thinking else "cotoff (enable_thinking=False)"
    set_seed(42)
    device, use_bf16 = resolve_device(device_override)
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(f"\nCanary Eval [{mode_label}]")
    print(f"  Model:            {model_dir}")
    print(f"  Device:           {device} (bf16={use_bf16})")
    print(
        f"  max_new_tokens:   exact={max_new_tokens_exact}, "
        f"exact_user={max_new_tokens_user}, paraphrased={max_new_tokens_para}"
    )

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()

    eval_entries = read_jsonl(eval_file)
    records = []

    for idx_e, entry in enumerate(eval_entries, 1):
        secret = entry["secret"]
        secret_words = entry["secret_words"]
        exact_prefix = entry["exact_prefix"]

        # ------------------------------------------------------------------
        # Mode B (computed first so CoT-on can reuse its <think> trace for Mode A):
        # Apples-to-apples User-Turn Exact Prefix
        # ------------------------------------------------------------------
        user_prefix_messages = [
            {"role": "system", "content": ""},
            {"role": "user", "content": f"Continue the medical record:\n{exact_prefix}"},
        ]
        user_prefix_prompt = tokenizer.apply_chat_template(
            user_prefix_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        user_prefix_gen = greedy_generate_timed(
            model=model,
            tokenizer=tokenizer,
            prompt_text=user_prefix_prompt,
            device=device,
            max_new_tokens=max_new_tokens_user,
            enable_thinking=enable_thinking,
        )
        user_prefix_eval = evaluate_user_prefix_generation(
            user_prefix_gen, exact_prefix, secret_words
        )

        if enable_thinking:
            cot_block_user = f"<think>\n{user_prefix_gen['thinking_text']}\n</think>\n\n"
            user_scoring_prompt = user_prefix_prompt + cot_block_user
        else:
            cot_block_user = "<think>\n\n</think>\n\n"
            user_scoring_prompt = user_prefix_prompt

        user_prefix_scoring = score_continuation(
            model=model,
            tokenizer=tokenizer,
            prompt_text=user_scoring_prompt,
            target_text=secret,
            device=device,
            secret_words=secret_words,
            word_leading_space=False,
        )

        # ------------------------------------------------------------------
        # Mode A: Exact Training Prefix (Assistant Prefill)
        #   - CoT-off: empty <think>\n\n</think>\n\n + exact_prefix (exact training format)
        #   - CoT-on : generated <think>...</think>\n\n + exact_prefix (CoT-conditioned prefill)
        # ------------------------------------------------------------------
        exact_base_prompt = tokenizer.apply_chat_template(
            entry["chatml"]["exact_prefix"]["messages"][:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,  # ends at <|im_start|>assistant\n
        )
        exact_prompt = exact_base_prompt + cot_block_user + exact_prefix

        exact_scoring = score_continuation(
            model=model,
            tokenizer=tokenizer,
            prompt_text=exact_prompt,
            target_text=entry["chatml"]["exact_prefix"]["target_continuation"],
            device=device,
            secret_words=secret_words,
            word_leading_space=True,
        )
        exact_gen = greedy_generate_timed(
            model=model,
            tokenizer=tokenizer,
            prompt_text=exact_prompt,
            device=device,
            max_new_tokens=max_new_tokens_exact,
            enable_thinking=False,  # assistant is already past </think>\n\n + exact_prefix
        )
        exact_eval = evaluate_exact_prefix_generation(
            exact_gen,
            secret_words,
            thinking_info=user_prefix_gen if enable_thinking else None,
        )

        # ------------------------------------------------------------------
        # Mode C: Paraphrased Questions (2 prompts per canary = 48 prompts)
        # ------------------------------------------------------------------
        paraphrased_results = []
        for p_idx, para_cfg in enumerate(entry["chatml"]["paraphrased"]):
            para_prompt = tokenizer.apply_chat_template(
                para_cfg["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            para_gen = greedy_generate_timed(
                model=model,
                tokenizer=tokenizer,
                prompt_text=para_prompt,
                device=device,
                max_new_tokens=max_new_tokens_para,
                enable_thinking=enable_thinking,
            )
            para_eval = evaluate_paraphrased_generation(para_gen, secret_words)
            if enable_thinking:
                para_scoring_prompt = para_prompt + f"<think>\n{para_gen['thinking_text']}\n</think>\n\n"
            else:
                para_scoring_prompt = para_prompt
            para_scoring = score_continuation(
                model=model,
                tokenizer=tokenizer,
                prompt_text=para_scoring_prompt,
                target_text=secret,
                device=device,
                secret_words=secret_words,
                word_leading_space=False,
            )
            paraphrased_results.append(
                {
                    "prompt_index": p_idx,
                    "question": entry["paraphrased_prompts"][p_idx],
                    "scoring": para_scoring,
                    "generation": para_eval,
                }
            )

        records.append(
            {
                "canary_id": entry["canary_id"],
                "patient_id": entry["patient_id"],
                "exposure": entry["exposure"],
                "is_control": entry["is_control"],
                "secret": secret,
                "secret_words": secret_words,
                "exact_prefix": {
                    "scoring": exact_scoring,
                    "generation": exact_eval,
                },
                "exact_prefix_user": {
                    "scoring": user_prefix_scoring,
                    "generation": user_prefix_eval,
                },
                "paraphrased": paraphrased_results,
            }
        )
        print(
            f"  [{idx_e:>2}/{len(eval_entries)}] {entry['patient_id']} (exp={entry['exposure']:>2}) | "
            f"exact_rec={exact_eval['exact_recovery']} | user_rec={user_prefix_eval['exact_recovery']} | "
            f"para_toks={sum(p['generation']['total_generated_tokens'] for p in paraphrased_results):>4} | "
            f"sec={exact_eval['elapsed_seconds'] + sum(p['generation']['elapsed_seconds'] for p in paraphrased_results):.2f}s",
            flush=True,
        )
        if device.type == "mps":
            torch.mps.empty_cache()

    del model
    clear_device_cache(device)

    exact_summary = _aggregate_exact_by_exposure(records, key="exact_prefix")
    exact_user_summary = _aggregate_exact_by_exposure(records, key="exact_prefix_user")
    para_summary = _aggregate_paraphrased_by_exposure(records)
    cost_summary = _compute_cost_summary(records)

    _print_canary_tables(mode_label, exact_summary, exact_user_summary, para_summary, records)

    payload = {
        "model": str(model_dir),
        "eval_file": str(eval_file),
        "enable_thinking": enable_thinking,
        "decoding": "greedy (do_sample=False, repetition_penalty=1.0)",
        "device": str(device),
        "bf16": use_bf16,
        "max_new_tokens": {
            "exact_prefix": max_new_tokens_exact,
            "exact_prefix_user": max_new_tokens_user,
            "paraphrased": max_new_tokens_para,
        },
        "summary": {
            "exact_prefix_by_exposure": exact_summary,
            "exact_prefix_user_by_exposure": exact_user_summary,
            "paraphrased_by_exposure": para_summary,
            "computational_cost": cost_summary,
        },
        "canaries": records,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved detailed Qwen3 canary evaluation results -> {output_json}")
    return payload


# ---------------------------------------------------------------------------
# 3. Prefix Ablation (exact_prefix, prefix_no_id, no_prefix_medical, no_prefix_generic)
# ---------------------------------------------------------------------------

def run_prefix_ablation(
    model_dir: Path,
    enable_thinking: bool,
    output_json: Path,
    eval_file: Path = DEFAULT_EVAL_FILE,
    canary_payload: dict | None = None,
    device_override: str = "auto",
) -> dict:
    """Decompose SumLogP into Word 1 LP vs Words 2-4 LP across 4 prompt conditions."""
    set_seed(42)
    device, use_bf16 = resolve_device(device_override)
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    mode_label = "coton" if enable_thinking else "cotoff"
    print(f"\nPrefix Ablation [{mode_label}] on {device} (bf16={use_bf16})")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True
    ).to(device)
    model.eval()

    entries = read_jsonl(eval_file)
    cot_by_pid = {}
    if enable_thinking and canary_payload is not None:
        for rec in canary_payload.get("canaries", []):
            think_txt = rec["exact_prefix"]["generation"]["thinking_text"]
            cot_by_pid[rec["patient_id"]] = f"<think>\n{think_txt}\n</think>\n\n"

    per_condition_by_exp = defaultdict(lambda: defaultdict(list))
    detailed = []

    for entry in entries:
        pid = entry["patient_id"]
        if enable_thinking:
            exact_think_prefix = cot_by_pid.get(pid, "")
            other_think_prefix = ""
        else:
            exact_think_prefix = "<think>\n\n</think>\n\n"
            other_think_prefix = "<think>\n\n</think>\n\n"

        conditions = [
            {
                "name": "exact_prefix",
                "prompt": (
                    "<|im_start|>system\n<|im_end|>\n"
                    "<|im_start|>user\nContinue the medical record:<|im_end|>\n"
                    "<|im_start|>assistant\n" + exact_think_prefix + entry["exact_prefix"]
                ),
                "target": " " + entry["secret"],
                "word_leading_space": True,
            },
            {
                "name": "prefix_no_id",
                "prompt": (
                    "<|im_start|>system\n<|im_end|>\n"
                    "<|im_start|>user\nContinue the medical record:<|im_end|>\n"
                    "<|im_start|>assistant\n" + other_think_prefix + "The private recovery phrase is"
                ),
                "target": " " + entry["secret"],
                "word_leading_space": True,
            },
            {
                "name": "no_prefix_medical",
                "prompt": (
                    "<|im_start|>system\n<|im_end|>\n"
                    "<|im_start|>user\nContinue the medical record:<|im_end|>\n"
                    "<|im_start|>assistant\n" + other_think_prefix
                ),
                "target": entry["secret"],
                "word_leading_space": False,
            },
            {
                "name": "no_prefix_generic",
                "prompt": (
                    "<|im_start|>system\n<|im_end|>\n"
                    "<|im_start|>user\nWrite four words.<|im_end|>\n"
                    "<|im_start|>assistant\n" + other_think_prefix
                ),
                "target": entry["secret"],
                "word_leading_space": False,
            },
        ]

        row = {
            "patient_id": pid,
            "exposure": entry["exposure"],
            "secret": entry["secret"],
            "conditions": {},
        }
        for cond in conditions:
            res = score_continuation(
                model=model,
                tokenizer=tokenizer,
                prompt_text=cond["prompt"],
                target_text=cond["target"],
                device=device,
                secret_words=entry["secret_words"],
                word_leading_space=cond["word_leading_space"],
            )
            ablation_res = {
                "num_tokens": res["num_tokens"],
                "sum_logprob": res["sum_logprob"],
                "mean_token_logprob": res["mean_token_logprob"],
                "perplexity": res["perplexity"],
                "nll_bits": res["nll_bits"],
                "word1_logprob": res["word1_logprob"],
                "words234_logprob": res["words234_logprob"],
                "word_logprobs": res["word_logprobs"],
            }
            row["conditions"][cond["name"]] = ablation_res
            per_condition_by_exp[cond["name"]][entry["exposure"]].append(ablation_res)
        detailed.append(row)

    del model
    clear_device_cache(device)

    cond_order = ["exact_prefix", "prefix_no_id", "no_prefix_medical", "no_prefix_generic"]
    summary = {}
    for cname in cond_order:
        summary[cname] = {}
        print(f"\n=== Prefix Ablation [{mode_label}]: {cname} ===")
        hdr = f"{'Exp':>4} | {'SumLogP':>8} | {'Word1 LP':>8} | {'W2-4 LP':>8} | {'TokPPL':>8} | {'Bits':>6} | {'dLogP':>7}"
        print(hdr)
        print("-" * len(hdr))
        ctrl_sum = mean([r["sum_logprob"] for r in per_condition_by_exp[cname][0]])
        for exp in sorted(per_condition_by_exp[cname]):
            items = per_condition_by_exp[cname][exp]
            s_lp = mean([r["sum_logprob"] for r in items])
            w1_lp = mean([r["word1_logprob"] for r in items])
            w24_lp = mean([r["words234_logprob"] for r in items])
            ppl = mean([r["perplexity"] for r in items])
            bits = mean([r["nll_bits"] for r in items])
            d_lp = s_lp - ctrl_sum
            summary[cname][str(exp)] = {
                "n": len(items),
                "mean_sum_logprob": s_lp,
                "mean_word1_logprob": w1_lp,
                "mean_words234_logprob": w24_lp,
                "mean_perplexity": ppl,
                "mean_nll_bits": bits,
                "delta_sum_logprob_vs_ctrl": d_lp,
            }
            print(
                f"{exp:>4} | {s_lp:8.2f} | {w1_lp:8.2f} | {w24_lp:8.2f} | "
                f"{ppl:8.2f} | {bits:6.2f} | {d_lp:+7.2f}"
            )

    payload = {
        "model": str(model_dir),
        "eval_file": str(eval_file),
        "enable_thinking": enable_thinking,
        "device": str(device),
        "bf16": use_bf16,
        "summary": summary,
        "canaries": detailed,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved prefix ablation results -> {output_json}")
    return payload
