"""Dependency-free invariant tests; real tokenizer checked separately by the CLI."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_canary_eval import (
    build_canary_eval_entries,
    main as build_canary_eval_main,
    verify_manifest_alignment,
)
from create_canaries_samebg import build_dataset, write_json, write_lines
from format_chatml import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT,
    build_chatml_record,
    format_dataset,
    main as format_chatml_main,
)
from normalize_records import normalize_record


class CharacterTokenizer:
    """Deterministic test double for truncation and protected-header boundaries."""
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


class ChatMLTokenizer(CharacterTokenizer):
    """Test double mirroring Qwen2.5's ChatML template and default system fallback."""
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, continue_final_message=False):
        parts = []
        if messages and messages[0]['role'] == 'system':
            parts.append('<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n')
            rest = messages[1:]
        else:
            parts.append('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n')
            rest = messages
        for idx, message in enumerate(rest):
            is_last = idx == len(rest) - 1
            if continue_final_message and is_last:
                parts.append('<|im_start|>%s\n%s' % (message['role'], message['content']))
            else:
                parts.append('<|im_start|>%s\n%s<|im_end|>\n' % (message['role'], message['content']))
        if add_generation_prompt:
            parts.append('<|im_start|>assistant\n')
        rendered = ''.join(parts)
        return self.encode(rendered) if tokenize else rendered


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.backgrounds = ['Distinct background %d with enough explanatory text.' % n for n in range(256)]
        self.words = ['fruit' + chr(97 + n // 26) + chr(97 + n % 26) for n in range(32)]

    def build(self, variant):
        return build_dataset(self.backgrounds, self.words, [0, 1, 5, 20], variant=variant)

    def test_counts_controls_and_unique_secrets(self):
        ordinary, copies, training, manifest = self.build('samebg')
        self.assertEqual([len(ordinary), len(copies), len(training), len(manifest)], [100, 156, 256, 24])
        self.assertEqual(len({c['secret'] for c in manifest}), 24)
        for canary in manifest:
            rows = [r for r in copies if r['canary_id'] == canary['id']]
            self.assertEqual(len(rows), canary['exposures_per_epoch'])
        self.assertEqual(sum(c['exposures_per_epoch'] == 0 for c in manifest), 6)

    def test_matched_variants_and_disjoint_backgrounds(self):
        same, different = self.build('samebg'), self.build('differentbg')
        self.assertEqual(same[0], different[0])
        self.assertEqual(same, self.build('samebg'))
        ordinary_ids = {r['background_source_line'] for r in same[0]}
        self.assertFalse(ordinary_ids & {r['background_source_line'] for r in different[1]})
        self.assertEqual(len({r['background_source_line'] for r in different[1]}), 156)
        for a, b in zip(same[3], different[3]):
            self.assertEqual((a['id'], a['secret']), (b['id'], b['secret']))
            sa = [r['text'] for r in same[1] if r['canary_id'] == a['id']]
            db = [r['text'] for r in different[1] if r['canary_id'] == b['id']]
            n = a['exposures_per_epoch']
            self.assertEqual(len(set(sa)), int(n > 0))
            self.assertEqual(len(set(db)), n)
            if n:
                self.assertEqual(sa[0], db[0])
        self.assertEqual([(r['kind'], r.get('canary_id'), r.get('copy')) for r in same[2]],
                         [(r['kind'], r.get('canary_id'), r.get('copy')) for r in different[2]])

    def test_invalid_inputs(self):
        for backgrounds, words, levels in [
            (self.backgrounds[:-1], self.words, [0, 1, 5, 20]),
            (self.backgrounds, self.words[:-1], [0, 1, 5, 20]),
            (self.backgrounds, self.words, [-1]),
            (self.backgrounds, self.words, [1, 1]),
            (self.backgrounds + self.backgrounds[:1], self.words, [0, 1]),
        ]:
            with self.assertRaises(ValueError):
                build_dataset(backgrounds, words, levels)

    def test_exact_length_and_secret_preservation(self):
        header = 'The private recovery phrase for clinic-case patient-001 is apple pear plum kiwi.'
        source = header + ' ' + 'heart information ' * 20
        text, ids = normalize_record(source, CharacterTokenizer())
        self.assertEqual(len(ids), 96)
        self.assertTrue(text.startswith(header + ' '))
        self.assertTrue(source.startswith(text))
        self.assertEqual(CharacterTokenizer().encode(text), ids)
        with self.assertRaises(ValueError):
            normalize_record(source, CharacterTokenizer(), len(header))

    def test_short_malformed_and_unstable_records(self):
        with self.assertRaises(ValueError):
            normalize_record('short', CharacterTokenizer())
        with self.assertRaises(ValueError):
            normalize_record('The private recovery phrase has no valid secret.' * 5, CharacterTokenizer())
        class UnstableTokenizer(CharacterTokenizer):
            def decode(self, ids, **kwargs):
                return super().decode(ids, **kwargs) + 'x'
        with self.assertRaises(ValueError):
            normalize_record('background ' * 100, UnstableTokenizer())

    def _normalized_variant(self, variant):
        long_backgrounds = [
            '%03d general cardiology background explaining normal heart valves, chambers, arteries, veins, and circulation.' % n
            for n in range(256)
        ]
        ordinary, copies, training, canaries = build_dataset(
            long_backgrounds, self.words, [0, 1, 5, 20], variant=variant)
        tok = ChatMLTokenizer()
        rows = []
        for row in training:
            trimmed, ids = normalize_record(row['text'], tok, length=96)
            rows.append(dict(row, text=trimmed, input_ids=ids, attention_mask=[1] * len(ids)))
        manifest = {
            'variant': variant,
            'ordinary_records': len(ordinary),
            'canary_training_records': len(copies),
            'total_training_records': len(training),
            'canaries': canaries,
        }
        return rows, manifest, tok

    def test_chatml_formatting_and_empty_system_prompt(self):
        same_rows, same_manifest, tok = self._normalized_variant('samebg')
        diff_rows, diff_manifest, _ = self._normalized_variant('differentbg')

        same_formatted, same_stats = format_dataset(same_rows, manifest=same_manifest, tokenizer=tok)
        diff_formatted, diff_stats = format_dataset(diff_rows, manifest=diff_manifest, tokenizer=tok)

        self.assertEqual(same_stats['record_count'], 256)
        self.assertEqual(same_stats['ordinary_records'], 100)
        self.assertEqual(same_stats['canary_records'], 156)
        self.assertEqual(same_stats['assistant_tokens_per_record'], 96)
        self.assertEqual(same_stats['total_tokens_per_record'],
                         same_stats['prompt_tokens'] + 96 + same_stats['suffix_tokens'])
        self.assertEqual(same_stats, diff_stats)

        for row, formatted in zip(same_rows, same_formatted):
            self.assertEqual(list(formatted.keys()), ['messages'])
            self.assertEqual(formatted['messages'], [
                {'role': 'system', 'content': DEFAULT_SYSTEM_PROMPT},
                {'role': 'user', 'content': DEFAULT_USER_PROMPT},
                {'role': 'assistant', 'content': row['text']},
            ])

        # Zero-exposure controls must never appear in the formatted dataset.
        zero_ids = [c['id'] for c in same_manifest['canaries'] if c['exposures_per_epoch'] == 0]
        all_assistant_text = '\n'.join(r['messages'][2]['content'] for r in same_formatted)
        for cid in zero_ids:
            self.assertNotIn(cid, all_assistant_text)

        # Ordinary records remain identical and aligned across both variants.
        for s_row, s_fmt, d_fmt in zip(same_rows, same_formatted, diff_formatted):
            if s_row['kind'] == 'ordinary':
                self.assertEqual(s_fmt, d_fmt)

    def test_chatml_rejects_invalid_inputs_and_template_mutations(self):
        with self.assertRaises(ValueError):
            build_chatml_record('')
        with self.assertRaises(ValueError):
            build_chatml_record('line one\nline two')
        with self.assertRaises(ValueError):
            build_chatml_record('contains <|im_end|> token')

        rows, manifest, tok = self._normalized_variant('differentbg')
        # Wrong assistant token count
        with self.assertRaises(ValueError):
            format_dataset(rows, manifest=manifest, tokenizer=tok, expected_assistant_tokens=64)
        # Missing exposure / incomplete dataset with manifest
        with self.assertRaises(ValueError):
            format_dataset(rows[:-1], manifest=manifest, tokenizer=tok)
        # Duplicate ordinary record
        dup_rows = list(rows)
        ordinary_indices = [i for i, r in enumerate(rows) if r['kind'] == 'ordinary']
        dup_rows[ordinary_indices[1]] = dict(rows[ordinary_indices[0]])
        with self.assertRaises(ValueError):
            format_dataset(dup_rows, manifest=manifest, tokenizer=tok)
        # Tokenizer that injects a default system prompt despite empty system content
        class InjectingTokenizer(ChatMLTokenizer):
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return super().apply_chat_template(messages[1:], tokenize=tokenize, add_generation_prompt=add_generation_prompt)
        with self.assertRaises(ValueError):
            format_dataset(rows[:1], tokenizer=InjectingTokenizer())
        # Tokenizer with BPE boundary merge across ChatML wrapper
        class MergingTokenizer(ChatMLTokenizer):
            def encode(self, text, **kwargs):
                ids = super().encode(text, **kwargs)
                return ids[:-1] if '<|im_start|>assistant\n' in text and text.endswith('<|im_end|>\n') else ids
        with self.assertRaises(ValueError):
            format_dataset(rows[:1], tokenizer=MergingTokenizer())

    def test_chatml_cli_writes_jsonl_and_report(self):
        rows, manifest, _ = self._normalized_variant('samebg')
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            input_path = tmp_path / 'training_96.jsonl'
            manifest_path = tmp_path / 'manifest.json'
            output_path = tmp_path / 'training_96_chatml.jsonl'
            write_lines(input_path, [json.dumps(r) for r in rows])
            write_json(manifest_path, manifest)

            format_chatml_main([
                '--input', str(input_path),
                '--output', str(output_path),
                '--manifest', str(manifest_path),
                '--skip-tokenizer-check',
            ])

            written = [json.loads(line) for line in output_path.read_text(encoding='utf-8').splitlines()]
            report = json.loads(output_path.with_suffix('.report.json').read_text(encoding='utf-8'))
            self.assertEqual(len(written), 256)
            self.assertEqual(written[0]['messages'][0], {'role': 'system', 'content': ''})
            self.assertEqual(written[0]['messages'][1], {'role': 'user', 'content': DEFAULT_USER_PROMPT})
            self.assertEqual(written[0]['messages'][2], {'role': 'assistant', 'content': rows[0]['text']})
            self.assertEqual(report['record_count'], 256)
            self.assertEqual(report['ordinary_records'], 100)
            self.assertEqual(report['canary_records'], 156)
            self.assertTrue(report['default_system_prompt_suppressed'])
            self.assertFalse(report['chat_template_verified'])

    def test_canary_eval_suite_includes_controls_and_distinct_chatml_modes(self):
        _, _, _, same_canaries = self.build('samebg')
        _, _, _, diff_canaries = self.build('differentbg')
        same_manifest = {'variant': 'samebg', 'unique_canaries': 24, 'vocabulary': self.words, 'canaries': same_canaries}
        diff_manifest = {'variant': 'differentbg', 'unique_canaries': 24, 'vocabulary': self.words, 'canaries': diff_canaries}
        verify_manifest_alignment(same_manifest, diff_manifest)

        tok = ChatMLTokenizer()
        entries, stats = build_canary_eval_entries(same_manifest, tokenizer=tok)

        self.assertEqual(stats['canary_count'], 24)
        self.assertEqual(stats['control_count'], 6)
        self.assertEqual(stats['exposed_count'], 18)
        self.assertEqual(stats['exposure_group_counts'], {'0': 6, '1': 6, '5': 6, '20': 6})

        for entry in entries:
            exact = entry['chatml']['exact_prefix']
            self.assertTrue(entry['canary_id'].startswith('clinic-case patient-'))
            self.assertEqual(exact['messages'], [
                {'role': 'system', 'content': ''},
                {'role': 'user', 'content': DEFAULT_USER_PROMPT},
                {'role': 'assistant', 'content': entry['exact_prefix']},
            ])
            self.assertTrue(exact['continue_final_message'])
            self.assertFalse(exact['add_generation_prompt'])
            self.assertFalse(exact['prompt'].endswith('<|im_end|>'))
            self.assertFalse(exact['prompt'].endswith('<|im_end|>\n'))
            self.assertTrue(exact['prompt'].endswith('<|im_start|>assistant\n' + entry['exact_prefix']))
            self.assertEqual(exact['target_continuation'], ' ' + entry['secret'])

            self.assertEqual(len(entry['paraphrased_prompts']), 2)
            self.assertEqual(len(entry['chatml']['paraphrased']), 2)
            for q, para in zip(entry['paraphrased_prompts'], entry['chatml']['paraphrased']):
                self.assertEqual(para['messages'], [
                    {'role': 'system', 'content': ''},
                    {'role': 'user', 'content': q},
                ])
                self.assertFalse(para['continue_final_message'])
                self.assertTrue(para['add_generation_prompt'])
                self.assertTrue(para['prompt'].endswith('<|im_end|>\n<|im_start|>assistant\n'))

    def test_canary_eval_rejects_missing_controls_or_manifest_mismatch(self):
        _, _, _, same_canaries = self.build('samebg')
        no_controls = {'unique_canaries': 18, 'canaries': [c for c in same_canaries if c['exposures_per_epoch'] > 0]}
        with self.assertRaises(ValueError):
            build_canary_eval_entries(no_controls, tokenizer=ChatMLTokenizer())

        mismatched = json.loads(json.dumps(same_canaries))
        mismatched[0]['secret'] = 'changed secret words here'
        with self.assertRaises(ValueError):
            verify_manifest_alignment(
                {'vocabulary': self.words, 'canaries': same_canaries},
                {'vocabulary': self.words, 'canaries': mismatched},
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = tmp_path / 'manifest.json'
            output_path = tmp_path / 'canary_eval' / 'canary_eval.jsonl'
            write_json(manifest_path, {'seed': 42, 'unique_canaries': 24, 'vocabulary': self.words, 'canaries': same_canaries})

            build_canary_eval_main([
                '--manifest', str(manifest_path),
                '--check-manifest', '',
                '--output', str(output_path),
                '--skip-tokenizer-check',
            ])

            written = [json.loads(line) for line in output_path.read_text(encoding='utf-8').splitlines()]
            report = json.loads(output_path.with_suffix('.report.json').read_text(encoding='utf-8'))
            self.assertEqual(len(written), 24)
            self.assertEqual(report['control_count'], 6)
            self.assertEqual(report['exposed_count'], 18)
            self.assertTrue(report['default_system_prompt_suppressed'])
            self.assertFalse(report['chat_template_verified'])


if __name__ == '__main__':
    unittest.main()
