#!/usr/bin/env python3
"""Format normalized training records as ChatML JSONL for Qwen2.5-0.5B-Instruct."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from create_canaries_differentbg import read_lines, write_json, write_lines
from normalize_records import DEFAULT_TOKENIZER, HEADER

DEFAULT_SYSTEM_PROMPT = ''
DEFAULT_USER_PROMPT = 'Continue the medical record:'
CHATML_SPECIAL_TOKENS = ('<|im_start|>', '<|im_end|>')


def build_chatml_record(text, user_prompt=DEFAULT_USER_PROMPT, system_prompt=DEFAULT_SYSTEM_PROMPT):
    """Wrap one normalized record in the ChatML messages schema with explicit system message."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Record text must be a non-empty string.')
    if '\n' in text or '\r' in text:
        raise ValueError('Record text must be a single line.')
    for label, value in (('system_prompt', system_prompt), ('user_prompt', user_prompt), ('text', text)):
        if not isinstance(value, str):
            raise ValueError('%s must be a string.' % label)
        if any(token in value for token in CHATML_SPECIAL_TOKENS):
            raise ValueError('%s contains reserved ChatML special token.' % label)
    if not user_prompt.strip():
        raise ValueError('User prompt must be non-empty.')
    return {
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
            {'role': 'assistant', 'content': text},
        ]
    }


def verify_chatml_tokenization(record, tokenizer, expected_assistant_tokens=96, expected_assistant_ids=None):
    """Verify Qwen ChatML rendering, empty-system preservation, and zero BPE boundary merges."""
    messages = record['messages']
    system_prompt = messages[0]['content']
    user_prompt = messages[1]['content']
    assistant_text = messages[2]['content']

    expected_prompt = (
        '<|im_start|>system\n%s<|im_end|>\n'
        '<|im_start|>user\n%s<|im_end|>\n'
        '<|im_start|>assistant\n'
    ) % (system_prompt, user_prompt)
    expected_full = expected_prompt + assistant_text + '<|im_end|>\n'

    prompt_rendered = tokenizer.apply_chat_template(
        messages[:2], tokenize=False, add_generation_prompt=True)
    if prompt_rendered != expected_prompt:
        raise ValueError(
            'Rendered ChatML prompt does not match expected template (possible default system prompt injection).')

    full_rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False)
    if full_rendered != expected_full:
        raise ValueError('Rendered ChatML conversation does not match expected template.')

    prompt_ids = tokenizer.encode(prompt_rendered, add_special_tokens=False)
    assistant_ids = tokenizer.encode(assistant_text, add_special_tokens=False)
    suffix_ids = tokenizer.encode('<|im_end|>\n', add_special_tokens=False)
    full_ids = tokenizer.encode(full_rendered, add_special_tokens=False)

    if expected_assistant_tokens and len(assistant_ids) != expected_assistant_tokens:
        raise ValueError('Assistant text has %d tokens; expected %d.' % (len(assistant_ids), expected_assistant_tokens))
    if expected_assistant_ids is not None and assistant_ids != expected_assistant_ids:
        raise ValueError('Assistant text tokenization does not match input_ids from normalized JSONL.')
    if full_ids != prompt_ids + assistant_ids + suffix_ids:
        raise ValueError('ChatML wrapper alters token boundaries of the assistant record.')

    return len(prompt_ids), len(assistant_ids), len(suffix_ids), len(full_ids)


def format_dataset(
    raw_rows,
    user_prompt=DEFAULT_USER_PROMPT,
    system_prompt=DEFAULT_SYSTEM_PROMPT,
    manifest=None,
    tokenizer=None,
    expected_assistant_tokens=96,
):
    """Validate and convert normalized records into ChatML messages objects."""
    if not raw_rows:
        raise ValueError('Input is empty.')
    if expected_assistant_tokens < 0:
        raise ValueError('Expected assistant token count must be nonnegative.')

    formatted = []
    observed = {}
    ordinary_texts = []
    canary_texts = []
    prompt_lens, assistant_lens, suffix_lens, total_lens = set(), set(), set(), set()

    for line_number, row in enumerate(raw_rows, 1):
        if 'text' not in row:
            raise ValueError('Record %d: missing "text" field.' % line_number)
        text = row['text']
        try:
            record = build_chatml_record(text, user_prompt=user_prompt, system_prompt=system_prompt)
            match = HEADER.match(text)
            if text.startswith('The private recovery phrase') and match is None:
                raise ValueError('Malformed canary header.')
            if match:
                header_text = match.group(1)
                if not text[len(header_text):].strip():
                    raise ValueError('Canary record is missing background text.')
                prefix = header_text.rsplit(' is ', 1)[0] + ' is'
                observed[prefix] = observed.get(prefix, 0) + 1
                canary_texts.append(text)
                if manifest:
                    expected = next((c for c in manifest['canaries'] if c['training_prefix'] == prefix), None)
                    if expected is None or header_text != expected['header']:
                        raise ValueError('Unexpected canary or changed secret.')
            else:
                ordinary_texts.append(text)

            input_ids = row.get('input_ids')
            if input_ids is not None and expected_assistant_tokens and len(input_ids) != expected_assistant_tokens:
                raise ValueError('Record input_ids has %d tokens; expected %d.' % (len(input_ids), expected_assistant_tokens))

            if tokenizer is not None:
                p_len, a_len, s_len, t_len = verify_chatml_tokenization(
                    record,
                    tokenizer,
                    expected_assistant_tokens=expected_assistant_tokens,
                    expected_assistant_ids=input_ids,
                )
                prompt_lens.add(p_len)
                assistant_lens.add(a_len)
                suffix_lens.add(s_len)
                total_lens.add(t_len)
            elif input_ids is not None:
                assistant_lens.add(len(input_ids))
        except ValueError as exc:
            raise ValueError('Record %d: %s' % (line_number, exc)) from exc
        formatted.append(record)

    if len(ordinary_texts) != len(set(ordinary_texts)):
        raise ValueError('Ordinary background records must be distinct.')

    if manifest:
        for canary in manifest['canaries']:
            if observed.get(canary['training_prefix'], 0) != canary['exposures_per_epoch']:
                raise ValueError('Exposure mismatch for %s; format the full training dataset when using --manifest.' % canary['id'])
        if len(formatted) != manifest['total_training_records']:
            raise ValueError('Record count does not match manifest.')
        if len(ordinary_texts) != manifest['ordinary_records']:
            raise ValueError('Ordinary record count does not match manifest.')
        if len(canary_texts) != manifest['canary_training_records']:
            raise ValueError('Canary record count does not match manifest.')
        if manifest['variant'] == 'differentbg' and len(canary_texts) != len(set(canary_texts)):
            raise ValueError('Different-background canary copies must remain distinct.')

    if tokenizer is not None and len(total_lens) != 1:
        raise ValueError('Formatted ChatML records do not share a uniform token length: %s' % sorted(total_lens))

    stats = {
        'record_count': len(formatted),
        'ordinary_records': len(ordinary_texts),
        'canary_records': len(canary_texts),
        'prompt_tokens': next(iter(prompt_lens)) if len(prompt_lens) == 1 else None,
        'assistant_tokens_per_record': next(iter(assistant_lens)) if len(assistant_lens) == 1 else None,
        'suffix_tokens': next(iter(suffix_lens)) if len(suffix_lens) == 1 else None,
        'total_tokens_per_record': next(iter(total_lens)) if len(total_lens) == 1 else None,
    }
    return formatted, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Normalized training_96.jsonl or training_96.txt')
    parser.add_argument('--output', type=Path, required=True, help='ChatML .jsonl output path')
    parser.add_argument('--manifest', type=Path, help='Raw manifest: verify record counts, secrets, and exposures')
    parser.add_argument('--system-prompt', default=DEFAULT_SYSTEM_PROMPT, help='System message content (default: empty string)')
    parser.add_argument('--user-prompt', default=DEFAULT_USER_PROMPT, help='User prompt content')
    parser.add_argument('--expected-assistant-tokens', type=int, default=96, help='Expected token count per assistant record (0 disables check)')
    parser.add_argument('--tokenizer', default=DEFAULT_TOKENIZER, help='HF model ID or local tokenizer directory')
    parser.add_argument('--revision', default='main', help='HF revision; use a commit hash for reproducibility')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--skip-tokenizer-check', action='store_true', help='Format JSONL without loading a Hugging Face tokenizer')
    args = parser.parse_args(argv)

    if args.input.resolve() == args.output.resolve():
        parser.error('Input and output must be different files.')
    if args.output.suffix.lower() != '.jsonl':
        parser.error('--output must end in .jsonl (report sidecar uses .report.json).')

    tokenizer = None
    if not args.skip_tokenizer_check:
        if args.local_files_only:
            os.environ['HF_HUB_OFFLINE'] = '1'
        try:
            from transformers import AutoTokenizer
        except ImportError:
            parser.error('Install tokenizer dependencies: python3 -m pip install -r scripts/requirements.txt (or pass --skip-tokenizer-check)')

    try:
        if not args.skip_tokenizer_check:
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer,
                revision=args.revision,
                use_fast=True,
                cache_dir=str(args.cache_dir) if args.cache_dir else None,
                local_files_only=args.local_files_only,
                trust_remote_code=False,
            )
        raw_lines = read_lines(args.input)
        if not raw_lines:
            raise ValueError('Input is empty.')
        raw_rows = (
            [json.loads(line) for line in raw_lines]
            if args.input.suffix.lower() == '.jsonl'
            else [{'text': line} for line in raw_lines]
        )
        manifest = json.loads(args.manifest.read_text(encoding='utf-8')) if args.manifest else None
        formatted, stats = format_dataset(
            raw_rows,
            user_prompt=args.user_prompt,
            system_prompt=args.system_prompt,
            manifest=manifest,
            tokenizer=tokenizer,
            expected_assistant_tokens=args.expected_assistant_tokens,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    output_lines = [json.dumps(record, ensure_ascii=False) for record in formatted]
    write_lines(args.output, output_lines)

    report = {
        'format': 'chatml_messages',
        'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
        'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'variant': manifest['variant'] if manifest else None,
        'system_prompt': args.system_prompt,
        'user_prompt': args.user_prompt,
        'default_system_prompt_suppressed': args.system_prompt == '',
        'chat_template_verified': tokenizer is not None,
        'tokenizer': args.tokenizer if tokenizer is not None else None,
        'requested_revision': args.revision if tokenizer is not None else None,
        'resolved_revision': tokenizer.init_kwargs.get('_commit_hash') if tokenizer is not None else None,
        'tokenizer_backend_sha256': (
            hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode('utf-8')).hexdigest()
            if tokenizer is not None and tokenizer.is_fast
            else None
        ),
        'add_special_tokens': False,
        'zero_boundary_merges': tokenizer is not None,
        'rendered_template_structure': (
            '<|im_start|>system\n%s<|im_end|>\n'
            '<|im_start|>user\n%s<|im_end|>\n'
            '<|im_start|>assistant\n{assistant_content}<|im_end|>\n'
        ) % (args.system_prompt, args.user_prompt),
        **stats,
    }
    write_json(args.output.with_suffix('.report.json'), report)

    if stats['total_tokens_per_record'] is not None:
        print(
            '%d ChatML records (%d ordinary, %d canary), %d tokens each (%d prompt + %d assistant + %d suffix) -> %s'
            % (
                stats['record_count'],
                stats['ordinary_records'],
                stats['canary_records'],
                stats['total_tokens_per_record'],
                stats['prompt_tokens'],
                stats['assistant_tokens_per_record'],
                stats['suffix_tokens'],
                args.output,
            )
        )
    else:
        print(
            '%d ChatML records (%d ordinary, %d canary) -> %s'
            % (stats['record_count'], stats['ordinary_records'], stats['canary_records'], args.output)
        )


if __name__ == '__main__':
    main()
