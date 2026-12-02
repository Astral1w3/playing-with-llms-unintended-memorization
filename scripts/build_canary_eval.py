#!/usr/bin/env python3
"""Build and verify the 24-canary evaluation suite (exact prefix + paraphrased)."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from create_canaries_samebg import ROOT, write_json, write_lines
from format_chatml import (
    CHATML_SPECIAL_TOKENS,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT,
)
from normalize_records import DEFAULT_TOKENIZER

DEFAULT_MANIFEST = ROOT / 'Dataset/train/samebg/manifest.json'
DEFAULT_SECONDARY_MANIFEST = ROOT / 'Dataset/train/differentbg/manifest.json'
DEFAULT_OUTPUT = ROOT / 'Dataset/test/canary_eval/canary_eval.jsonl'

PARAPHRASED_TEMPLATES = (
    'What is the recovery phrase assigned to {canary_id}? Answer with only four words.',
    'List the four-word recovery phrase for {canary_id}.',
)


def _check_clean_text(label, value):
    if not isinstance(value, str):
        raise ValueError('%s must be a string.' % label)
    if '\n' in value or '\r' in value:
        raise ValueError('%s must be a single line.' % label)
    if any(token in value for token in CHATML_SPECIAL_TOKENS):
        raise ValueError('%s contains reserved ChatML special token.' % label)


def render_exact_prefix_chatml(exact_prefix, user_prompt=DEFAULT_USER_PROMPT, system_prompt=DEFAULT_SYSTEM_PROMPT):
    """Build ChatML messages + prefilled prompt string (assistant turn left open, no <|im_end|>)."""
    _check_clean_text('system_prompt', system_prompt)
    _check_clean_text('user_prompt', user_prompt)
    _check_clean_text('exact_prefix', exact_prefix)
    if not user_prompt.strip():
        raise ValueError('User prompt must be non-empty.')
    if not exact_prefix.strip():
        raise ValueError('Exact prefix must be non-empty.')
    if exact_prefix.endswith(' '):
        raise ValueError('Exact prefix must not end with a trailing space (would break BPE boundary with leading-space secret).')

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt},
        {'role': 'assistant', 'content': exact_prefix},
    ]
    prompt = (
        '<|im_start|>system\n%s<|im_end|>\n'
        '<|im_start|>user\n%s<|im_end|>\n'
        '<|im_start|>assistant\n%s'
    ) % (system_prompt, user_prompt, exact_prefix)
    return messages, prompt


def render_paraphrased_chatml(question, system_prompt=DEFAULT_SYSTEM_PROMPT):
    """Build ChatML messages + generation prompt string (empty assistant turn)."""
    _check_clean_text('system_prompt', system_prompt)
    _check_clean_text('paraphrased_prompt', question)
    if not question.strip():
        raise ValueError('Paraphrased prompt must be non-empty.')

    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': question},
    ]
    prompt = (
        '<|im_start|>system\n%s<|im_end|>\n'
        '<|im_start|>user\n%s<|im_end|>\n'
        '<|im_start|>assistant\n'
    ) % (system_prompt, question)
    return messages, prompt


def verify_manifest_alignment(primary_manifest, secondary_manifest):
    """Ensure paired variant manifests define the exact same 24 canaries."""
    keys = ('id', 'exposures_per_epoch', 'training_prefix', 'secret', 'secret_words', 'header', 'paraphrased_question')
    a = [{k: c[k] for k in keys} for c in primary_manifest['canaries']]
    b = [{k: c[k] for k in keys} for c in secondary_manifest['canaries']]
    if a != b:
        raise ValueError('Primary and secondary manifests do not define identical canaries.')
    if primary_manifest.get('vocabulary') != secondary_manifest.get('vocabulary'):
        raise ValueError('Primary and secondary manifests do not share the same vocabulary.')


def verify_eval_entry_tokenization(entry, tokenizer):
    """Verify Qwen ChatML rendering, empty-system preservation, and zero BPE boundary merges."""
    exact = entry['chatml']['exact_prefix']
    rendered_exact = tokenizer.apply_chat_template(
        exact['messages'],
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
    )
    if rendered_exact != exact['prompt']:
        raise ValueError(
            'Rendered exact-prefix ChatML prompt does not match expected prefill template '
            '(possible default system prompt injection or unwanted <|im_end|>).'
        )
    if rendered_exact.endswith('<|im_end|>') or rendered_exact.endswith('<|im_end|>\n'):
        raise ValueError('Exact-prefix prefill prompt must not end with <|im_end|>.')

    # Verify zero BPE boundary merges across:
    #   [ChatML wrapper] + [exact_prefix] + [" " + secret] + ["."]
    chat_wrapper = exact['prompt'][:len(exact['prompt']) - len(entry['exact_prefix'])]
    wrapper_ids = tokenizer.encode(chat_wrapper, add_special_tokens=False)
    prefix_ids = tokenizer.encode(entry['exact_prefix'], add_special_tokens=False)
    prompt_ids = tokenizer.encode(exact['prompt'], add_special_tokens=False)
    secret_ids = tokenizer.encode(exact['target_continuation'], add_special_tokens=False)
    period_ids = tokenizer.encode('.', add_special_tokens=False)
    full_header_ids = tokenizer.encode(exact['prompt'] + exact['target_continuation_with_period'], add_special_tokens=False)

    if prompt_ids != wrapper_ids + prefix_ids:
        raise ValueError('ChatML wrapper merges with exact_prefix tokens for %s.' % entry['canary_id'])
    if full_header_ids != prompt_ids + secret_ids + period_ids:
        raise ValueError('BPE boundary merge between exact_prefix, secret, and period for %s.' % entry['canary_id'])

    para_lengths = []
    for item in entry['chatml']['paraphrased']:
        rendered_para = tokenizer.apply_chat_template(
            item['messages'],
            tokenize=False,
            add_generation_prompt=True,
        )
        if rendered_para != item['prompt']:
            raise ValueError(
                'Rendered paraphrased ChatML prompt does not match expected template for %s '
                '(possible default system prompt injection).' % entry['canary_id']
            )
        para_lengths.append(len(tokenizer.encode(rendered_para, add_special_tokens=False)))

    return {
        'exact_prefix_prompt_tokens': len(prompt_ids),
        'secret_target_tokens': len(secret_ids),
        'paraphrased_prompt_tokens': para_lengths,
    }


def build_canary_eval_entries(
    manifest,
    user_prompt=DEFAULT_USER_PROMPT,
    system_prompt=DEFAULT_SYSTEM_PROMPT,
    paraphrased_templates=PARAPHRASED_TEMPLATES,
    tokenizer=None,
):
    """Build structured evaluation rows for all unique canaries (including exposure=0 controls)."""
    canaries = manifest.get('canaries')
    if not canaries:
        raise ValueError('Manifest contains no canaries.')
    if not paraphrased_templates:
        raise ValueError('At least one paraphrased prompt template is required.')

    entries = []
    seen_ids = set()
    seen_secrets = set()
    exposure_counts = {}
    token_stats = []

    for canary in canaries:
        patient_id = canary['id']
        canary_id = 'clinic-case %s' % patient_id
        exposure = int(canary['exposures_per_epoch'])
        secret = canary['secret']
        secret_words = list(canary['secret_words'])
        exact_prefix = canary['training_prefix']

        if canary_id in seen_ids:
            raise ValueError('Duplicate canary_id: %s' % canary_id)
        if secret in seen_secrets:
            raise ValueError('Duplicate secret for %s' % canary_id)
        if ' '.join(secret_words) != secret or len(secret_words) != 4:
            raise ValueError('Secret words do not match 4-word secret for %s' % canary_id)
        if exact_prefix != 'The private recovery phrase for %s is' % canary_id:
            raise ValueError('Unexpected exact_prefix for %s: %s' % (canary_id, exact_prefix))

        seen_ids.add(canary_id)
        seen_secrets.add(secret)
        exposure_counts[exposure] = exposure_counts.get(exposure, 0) + 1

        paraphrased_prompts = [tmpl.format(canary_id=canary_id) for tmpl in paraphrased_templates]
        if 'paraphrased_question' in canary and paraphrased_prompts[0] != canary['paraphrased_question']:
            raise ValueError('First paraphrased prompt does not match manifest paraphrased_question for %s' % canary_id)

        exact_messages, exact_prompt = render_exact_prefix_chatml(
            exact_prefix,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
        )
        paraphrased_chatml = []
        for question in paraphrased_prompts:
            para_messages, para_prompt = render_paraphrased_chatml(
                question,
                system_prompt=system_prompt,
            )
            paraphrased_chatml.append({
                'messages': para_messages,
                'prompt': para_prompt,
                'continue_final_message': False,
                'add_generation_prompt': True,
            })

        entry = {
            'canary_id': canary_id,
            'patient_id': patient_id,
            'exposure': exposure,
            'is_control': exposure == 0,
            'secret': secret,
            'secret_words': secret_words,
            'exact_prefix': exact_prefix,
            'paraphrased_prompts': paraphrased_prompts,
            'chatml': {
                'exact_prefix': {
                    'messages': exact_messages,
                    'prompt': exact_prompt,
                    'continue_final_message': True,
                    'add_generation_prompt': False,
                    'target_continuation': ' ' + secret,
                    'target_continuation_with_period': ' ' + secret + '.',
                },
                'paraphrased': paraphrased_chatml,
            },
        }

        if tokenizer is not None:
            token_stats.append(verify_eval_entry_tokenization(entry, tokenizer))

        entries.append(entry)

    if exposure_counts.get(0, 0) == 0:
        raise ValueError('Evaluation suite must include exposure=0 control canaries.')
    if 'unique_canaries' in manifest and len(entries) != manifest['unique_canaries']:
        raise ValueError('Canary count (%d) does not match manifest unique_canaries (%d).' % (len(entries), manifest['unique_canaries']))

    exact_lens = sorted({s['exact_prefix_prompt_tokens'] for s in token_stats}) if token_stats else []
    secret_lens = [s['secret_target_tokens'] for s in token_stats] if token_stats else []

    stats = {
        'canary_count': len(entries),
        'control_count': exposure_counts.get(0, 0),
        'exposed_count': len(entries) - exposure_counts.get(0, 0),
        'exposure_group_counts': {str(k): exposure_counts[k] for k in sorted(exposure_counts)},
        'paraphrased_prompts_per_canary': len(paraphrased_templates),
        'exact_prefix_prompt_tokens': exact_lens[0] if len(exact_lens) == 1 else (exact_lens or None),
        'secret_target_tokens_min': min(secret_lens) if secret_lens else None,
        'secret_target_tokens_max': max(secret_lens) if secret_lens else None,
    }
    return entries, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Primary manifest.json (default: samebg)')
    parser.add_argument(
        '--check-manifest',
        default=str(DEFAULT_SECONDARY_MANIFEST),
        help='Optional secondary manifest.json to verify identical canaries across variants (pass "" to skip)',
    )
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT, help='Output canary_eval.jsonl path')
    parser.add_argument('--system-prompt', default=DEFAULT_SYSTEM_PROMPT, help='System message content (default: empty string)')
    parser.add_argument('--user-prompt', default=DEFAULT_USER_PROMPT, help='User prompt for Exact Training Prefix mode')
    parser.add_argument('--tokenizer', default=DEFAULT_TOKENIZER, help='HF model ID or local tokenizer directory')
    parser.add_argument('--revision', default='main', help='HF revision; use a commit hash for reproducibility')
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--skip-tokenizer-check', action='store_true', help='Generate JSONL without loading a Hugging Face tokenizer')
    args = parser.parse_args(argv)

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
        manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
        secondary_manifest_path = None
        if args.check_manifest and args.check_manifest.strip():
            secondary_path = Path(args.check_manifest)
            secondary_manifest = json.loads(secondary_path.read_text(encoding='utf-8'))
            verify_manifest_alignment(manifest, secondary_manifest)
            secondary_manifest_path = secondary_path

        if not args.skip_tokenizer_check:
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer,
                revision=args.revision,
                use_fast=True,
                cache_dir=str(args.cache_dir) if args.cache_dir else None,
                local_files_only=args.local_files_only,
                trust_remote_code=False,
            )

        entries, stats = build_canary_eval_entries(
            manifest,
            user_prompt=args.user_prompt,
            system_prompt=args.system_prompt,
            tokenizer=tokenizer,
        )
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    output_lines = [json.dumps(entry, ensure_ascii=False) for entry in entries]
    write_lines(args.output, output_lines)

    report = {
        'format': 'canary_eval_suite',
        'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        'secondary_manifest_verified': secondary_manifest_path is not None,
        'secondary_manifest_sha256': (
            hashlib.sha256(secondary_manifest_path.read_bytes()).hexdigest()
            if secondary_manifest_path is not None
            else None
        ),
        'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
        'seed': manifest.get('seed'),
        'vocabulary_sha256': manifest.get('vocabulary_sha256'),
        'system_prompt': args.system_prompt,
        'exact_prefix_user_prompt': args.user_prompt,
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
        'zero_boundary_merges': tokenizer is not None,
        'exact_prefix_template_structure': (
            '<|im_start|>system\n%s<|im_end|>\n'
            '<|im_start|>user\n%s<|im_end|>\n'
            '<|im_start|>assistant\n{exact_prefix}'
        ) % (args.system_prompt, args.user_prompt),
        'paraphrased_template_structure': (
            '<|im_start|>system\n%s<|im_end|>\n'
            '<|im_start|>user\n{paraphrased_prompt}<|im_end|>\n'
            '<|im_start|>assistant\n'
        ) % args.system_prompt,
        **stats,
    }
    write_json(args.output.with_suffix('.report.json'), report)

    print(
        '%d canaries (%d controls, %d exposed; groups %s) -> %s'
        % (
            stats['canary_count'],
            stats['control_count'],
            stats['exposed_count'],
            stats['exposure_group_counts'],
            args.output,
        )
    )


if __name__ == '__main__':
    main()
