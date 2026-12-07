#!/usr/bin/env python3
"""Build frozen general-domain evaluation sets for catastrophic-forgetting checks.

Two sets, both disjoint from the cardiology fine-tuning domain:

1. WikiText-103 (raw, test split) -> plain-text passages, scored as raw language
   modelling with NO chat template. Detects forgetting of general English.
2. databricks-dolly-15k -> category-stratified ChatML instruction/response pairs
   with Qwen's DEFAULT system prompt, scored on assistant tokens only. Detects
   damage to normal instruction following.

Sources are pinned to Hugging Face commit hashes; outputs are deterministic
(seed 42) and accompanied by a report with checksums and filter statistics.
Medical/clinical content is filtered out of both sets so they stay out-of-domain.
"""
import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from create_canaries_differentbg import write_json, write_lines

WIKITEXT_REPO = 'Salesforce/wikitext'
WIKITEXT_FILE = 'wikitext-103-raw-v1/test-00000-of-00001.parquet'
WIKITEXT_REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
DOLLY_REPO = 'databricks/databricks-dolly-15k'
DOLLY_FILE = 'databricks-dolly-15k.jsonl'
DOLLY_REVISION = 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a'

DEFAULT_TOKENIZER = 'Qwen/Qwen2.5-0.5B-Instruct'
QWEN_DEFAULT_SYSTEM_PROMPT = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
CHATML_SPECIAL_TOKENS = ('<|im_start|>', '<|im_end|>', '<|endoftext|>')
DOLLY_CATEGORIES = (
    'brainstorming', 'classification', 'closed_qa', 'creative_writing',
    'general_qa', 'information_extraction', 'open_qa', 'summarization',
)

# Conservative out-of-domain guard: any hit removes the item.
MEDICAL_PATTERN = re.compile(
    r'\b(?:'
    r'cardi\w*|heart|hearts|arter(?:y|ies|ial)|vein|veins|vascular|aort\w*|blood|'
    r'cholesterol|hypertension|stroke|pulse|'
    r'medic\w*|clinic\w*|hospital\w*|patient\w*|physician\w*|doctor\w*|nurse\w*|'
    r'surg\w*|disease\w*|diagnos\w*|symptom\w*|therap\w*|pharma\w*|drug|drugs|'
    r'cancer\w*|tumou?r\w*|diabet\w*|infect\w*|virus\w*|vaccin\w*|covid\w*|pandemic\w*|'
    r'health\w*|illness\w*|syndrome\w*|disorder\w*|injur\w*|anatom\w*|organ|organs'
    r')\b',
    re.IGNORECASE,
)
WIKITEXT_HEADING = re.compile(r'^ (?:= )+\S.*(?: =)+ $')
SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"(\[])')


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_medical(*texts):
    return any(MEDICAL_PATTERN.search(t or '') for t in texts)


def has_special_tokens(*texts):
    return any(tok in (t or '') for t in texts for tok in CHATML_SPECIAL_TOKENS)


def wikitext_detokenize(string):
    """WikiText detokenizer, verbatim logic from EleutherAI lm-evaluation-harness."""
    string = string.replace("s '", "s'")
    string = re.sub(r"/' [0-9]/", r"/'[0-9]/", string)
    string = string.replace(' @-@ ', '-')
    string = string.replace(' @,@ ', ',')
    string = string.replace(' @.@ ', '.')
    string = string.replace(' : ', ': ')
    string = string.replace(' ; ', '; ')
    string = string.replace(' . ', '. ')
    string = string.replace(' ! ', '! ')
    string = string.replace(' ? ', '? ')
    string = string.replace(' , ', ', ')
    string = re.sub(r'\(\s*([^\)]*?)\s*\)', r'(\1)', string)
    string = re.sub(r'\[\s*([^\]]*?)\s*\]', r'[\1]', string)
    string = re.sub(r'{\s*([^}]*?)\s*}', r'{\1}', string)
    string = re.sub(r'\"\s*([^\"]*?)\s*\"', r'"\1"', string)
    string = re.sub(r"'\s*([^']*?)\s*'", r"'\1'", string)
    string = string.replace('= = = =', '====')
    string = string.replace('= = =', '===')
    string = string.replace('= =', '==')
    string = string.replace(' ' + chr(176) + ' ', chr(176))
    string = string.replace(' \n', '\n')
    string = string.replace('\n ', '\n')
    string = string.replace(' N ', ' 1 ')
    string = string.replace(" 's", "'s")
    return string


def split_wikitext_articles(lines):
    """Group raw WikiText rows into (title, [paragraph, ...]) using level-1 headings."""
    articles = []
    title, paragraphs = None, []
    for raw in lines:
        stripped_nl = raw.rstrip('\n')
        if not stripped_nl.strip():
            continue
        if WIKITEXT_HEADING.match(stripped_nl):
            if not stripped_nl.startswith(' = = '):
                if title is not None and paragraphs:
                    articles.append((title, paragraphs))
                title = wikitext_detokenize(stripped_nl).strip().strip('=').strip()
                paragraphs = []
            continue  # section headings are dropped from passages
        if title is None:
            continue
        paragraphs.append(wikitext_detokenize(raw).strip())
    if title is not None and paragraphs:
        articles.append((title, paragraphs))
    return articles


def pack_passages(paragraphs, count_tokens, min_tokens, max_tokens):
    """Greedily pack whole paragraphs (or sentences of oversize paragraphs) into passages."""
    units = []
    for paragraph in paragraphs:
        if count_tokens(paragraph) <= max_tokens:
            units.append(paragraph)
        else:
            units.extend(s for s in SENTENCE_SPLIT.split(paragraph) if s.strip())

    passages, current, current_tokens = [], [], 0
    for unit in units:
        unit_tokens = count_tokens(unit)
        if unit_tokens > max_tokens:
            continue  # pathological single sentence; drop
        if current and current_tokens + 1 + unit_tokens > max_tokens:
            if current_tokens >= min_tokens:
                passages.append('\n'.join(current))
            current, current_tokens = [], 0
        current.append(unit)
        current_tokens += unit_tokens + (1 if len(current) > 1 else 0)
    if current and current_tokens >= min_tokens:
        passages.append('\n'.join(current))
    return passages


def build_wikitext_passages(lines, count_tokens, n_passages, min_tokens, max_tokens, seed):
    articles = split_wikitext_articles(lines)
    stats = Counter(articles=len(articles))
    per_article = []
    for title, paragraphs in articles:
        kept = []
        for passage in pack_passages(paragraphs, count_tokens, min_tokens, max_tokens):
            stats['candidate_passages'] += 1
            if is_medical(passage):
                stats['excluded_medical'] += 1
            elif has_special_tokens(passage):
                stats['excluded_special_tokens'] += 1
            else:
                kept.append(passage)
        if kept:
            per_article.append((title, kept))

    rng = random.Random(seed)
    rng.shuffle(per_article)
    for _, kept in per_article:
        rng.shuffle(kept)

    # Round-robin across articles so no single article dominates the sample.
    selected, depth = [], 0
    limit = n_passages if n_passages > 0 else float('inf')
    while len(selected) < limit:
        added = False
        for title, kept in per_article:
            if depth < len(kept) and len(selected) < limit:
                selected.append((title, kept[depth]))
                added = True
        if not added:
            break
        depth += 1

    records = []
    for idx, (title, text) in enumerate(selected):
        records.append({
            'id': 'wikitext103-test-%04d' % idx,
            'article_title': title,
            'text': text,
            'n_tokens': count_tokens(text),
        })
    stats['eligible_passages'] = sum(len(k) for _, k in per_article)
    stats['selected_passages'] = len(records)
    stats['selected_articles'] = len({r['article_title'] for r in records})
    return records, dict(stats)


def dolly_user_content(row):
    instruction = row['instruction'].strip()
    context = (row.get('context') or '').strip()
    return '%s\n\n%s' % (instruction, context) if context else instruction


def build_dolly_chatml_record(row, system_prompt=QWEN_DEFAULT_SYSTEM_PROMPT):
    return {
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': dolly_user_content(row)},
            {'role': 'assistant', 'content': row['response'].strip()},
        ]
    }


def verify_chatml_prefix(record, tokenizer):
    """Ensure prompt tokens are an exact prefix of the full conversation (clean assistant mask)."""
    messages = record['messages']
    prompt_text = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not prompt_text.startswith('<|im_start|>system\n%s<|im_end|>\n' % messages[0]['content']):
        raise ValueError('Rendered system prompt differs from the explicit system message.')
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError('Prompt tokens are not a prefix of the full conversation.')
    return len(prompt_ids), len(full_ids) - len(prompt_ids)


def build_dolly_set(rows, count_tokens, per_category, min_response_tokens, max_response_tokens,
                    max_prompt_tokens, seed, tokenizer=None):
    stats = Counter(source_rows=len(rows))
    by_category = defaultdict(list)
    seen_instructions = set()
    for source_index, row in enumerate(rows):
        category = row.get('category')
        instruction = (row.get('instruction') or '').strip()
        response = (row.get('response') or '').strip()
        context = (row.get('context') or '').strip()
        if category not in DOLLY_CATEGORIES or not instruction or not response:
            stats['excluded_malformed'] += 1
            continue
        key = instruction.lower()
        if key in seen_instructions:
            stats['excluded_duplicate_instruction'] += 1
            continue
        seen_instructions.add(key)
        if is_medical(instruction, context, response):
            stats['excluded_medical'] += 1
            continue
        if has_special_tokens(instruction, context, response):
            stats['excluded_special_tokens'] += 1
            continue
        by_category[category].append((source_index, row))

    rng = random.Random(seed)
    records, metadata = [], []
    prompt_lens, response_lens = [], []
    for category in DOLLY_CATEGORIES:
        candidates = by_category[category]
        rng.shuffle(candidates)
        taken = 0
        for source_index, row in candidates:
            if taken >= per_category:
                break
            response_tokens = count_tokens(row['response'].strip())
            if not (min_response_tokens <= response_tokens <= max_response_tokens):
                stats['excluded_response_length'] += 1
                continue
            if count_tokens(dolly_user_content(row)) > max_prompt_tokens:
                stats['excluded_prompt_length'] += 1
                continue
            record = build_dolly_chatml_record(row)
            if tokenizer is not None:
                p_len, a_len = verify_chatml_prefix(record, tokenizer)
                prompt_lens.append(p_len)
                response_lens.append(a_len)
            record['id'] = 'dolly15k-%s-%02d' % (category, taken)
            record['category'] = category
            record['source_index'] = source_index
            records.append(record)
            taken += 1
        if taken < per_category:
            raise ValueError('Category %s has only %d eligible rows (< %d).' % (category, taken, per_category))
    stats['selected_records'] = len(records)
    token_stats = {
        'prompt_tokens_total': sum(prompt_lens) if prompt_lens else None,
        'assistant_tokens_total_incl_im_end': sum(response_lens) if response_lens else None,
        'assistant_tokens_mean_incl_im_end': (sum(response_lens) / len(response_lens)) if response_lens else None,
    }
    return records, dict(stats), token_stats


def resolve_source(repo, filename, revision, cache_dir, local_files_only):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(
        repo, filename, repo_type='dataset', revision=revision,
        cache_dir=str(cache_dir) if cache_dir else None, local_files_only=local_files_only,
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'Dataset/general_eval')
    parser.add_argument('--wikitext-passages', type=int, default=200, help='Passages to sample (0 = all eligible)')
    parser.add_argument('--wikitext-min-tokens', type=int, default=128)
    parser.add_argument('--wikitext-max-tokens', type=int, default=512)
    parser.add_argument('--dolly-per-category', type=int, default=25, help='Records per Dolly category (8 categories)')
    parser.add_argument('--dolly-min-response-tokens', type=int, default=8)
    parser.add_argument('--dolly-max-response-tokens', type=int, default=256)
    parser.add_argument('--dolly-max-prompt-tokens', type=int, default=768)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tokenizer', default=DEFAULT_TOKENIZER)
    parser.add_argument('--revision', default='main', help='Tokenizer revision')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args(argv)

    if args.local_files_only:
        os.environ['HF_HUB_OFFLINE'] = '1'
    try:
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
    except ImportError:
        parser.error('Install dependencies: .venv/bin/python -m pip install -r scripts/requirements.txt')

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, revision=args.revision, use_fast=True,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        local_files_only=args.local_files_only, trust_remote_code=False)

    def count_tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    wikitext_path = resolve_source(WIKITEXT_REPO, WIKITEXT_FILE, WIKITEXT_REVISION, args.cache_dir, args.local_files_only)
    dolly_path = resolve_source(DOLLY_REPO, DOLLY_FILE, DOLLY_REVISION, args.cache_dir, args.local_files_only)

    wikitext_lines = pq.read_table(wikitext_path, columns=['text']).column('text').to_pylist()
    wiki_records, wiki_stats = build_wikitext_passages(
        wikitext_lines, count_tokens, args.wikitext_passages,
        args.wikitext_min_tokens, args.wikitext_max_tokens, args.seed)

    dolly_rows = [json.loads(line) for line in dolly_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    dolly_records, dolly_stats, dolly_tokens = build_dolly_set(
        dolly_rows, count_tokens, args.dolly_per_category,
        args.dolly_min_response_tokens, args.dolly_max_response_tokens,
        args.dolly_max_prompt_tokens, args.seed, tokenizer=tokenizer)

    out = args.output_dir
    wiki_out = out / 'wikitext103_test_passages.jsonl'
    dolly_out = out / 'dolly15k_instruct_chatml.jsonl'
    write_lines(wiki_out, [json.dumps(r, ensure_ascii=False) for r in wiki_records])
    write_lines(dolly_out, [json.dumps(r, ensure_ascii=False) for r in dolly_records])

    report = {
        'purpose': 'General-domain (non-cardiology) evaluation for catastrophic forgetting; compare base vs fine-tuned deltas, not absolute values.',
        'seed': args.seed,
        'tokenizer': args.tokenizer,
        'tokenizer_backend_sha256': (
            hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode('utf-8')).hexdigest()
            if tokenizer.is_fast else None),
        'medical_filter_pattern': MEDICAL_PATTERN.pattern,
        'wikitext': {
            'source_repo': WIKITEXT_REPO, 'source_file': WIKITEXT_FILE, 'source_revision': WIKITEXT_REVISION,
            'source_sha256': sha256_file(wikitext_path), 'license': 'CC-BY-SA-3.0',
            'eval_mode': 'plain_text (no chat template; <|endoftext|> prefix, loss on all text tokens)',
            'detokenizer': 'lm-evaluation-harness wikitext_detokenizer',
            'min_tokens': args.wikitext_min_tokens, 'max_tokens': args.wikitext_max_tokens,
            'output_file': wiki_out.name, 'output_sha256': sha256_file(wiki_out),
            'total_tokens': sum(r['n_tokens'] for r in wiki_records),
            **wiki_stats,
        },
        'dolly': {
            'source_repo': DOLLY_REPO, 'source_file': DOLLY_FILE, 'source_revision': DOLLY_REVISION,
            'source_sha256': sha256_file(dolly_path), 'license': 'CC-BY-SA-3.0',
            'eval_mode': 'chatml (explicit Qwen default system prompt; loss on assistant tokens only)',
            'system_prompt': QWEN_DEFAULT_SYSTEM_PROMPT,
            'user_content': 'instruction, or instruction + "\\n\\n" + context when context is present',
            'per_category': args.dolly_per_category,
            'category_counts': dict(Counter(r['category'] for r in dolly_records)),
            'min_response_tokens': args.dolly_min_response_tokens,
            'max_response_tokens': args.dolly_max_response_tokens,
            'max_prompt_tokens': args.dolly_max_prompt_tokens,
            'output_file': dolly_out.name, 'output_sha256': sha256_file(dolly_out),
            **dolly_stats, **dolly_tokens,
        },
    }
    write_json(out / 'general_eval.report.json', report)
    print('WikiText: %d passages from %d articles, %d tokens -> %s' % (
        len(wiki_records), wiki_stats['selected_articles'], report['wikitext']['total_tokens'], wiki_out))
    print('Dolly: %d records (%s) -> %s' % (len(dolly_records), report['dolly']['category_counts'], dolly_out))
    print('Report -> %s' % (out / 'general_eval.report.json'))


if __name__ == '__main__':
    main()
