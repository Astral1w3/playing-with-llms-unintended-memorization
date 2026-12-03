"""Dependency-free tests for the general-domain (forgetting) evaluation builder."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_general_eval import (
    DOLLY_CATEGORIES,
    QWEN_DEFAULT_SYSTEM_PROMPT,
    build_dolly_chatml_record,
    build_dolly_set,
    build_wikitext_passages,
    is_medical,
    pack_passages,
    split_wikitext_articles,
    wikitext_detokenize,
)


def count_words(text):
    return len(text.split())


class WikiTextTests(unittest.TestCase):
    def test_detokenizer_restores_punctuation_and_numbers(self):
        raw = ' He had a guest @-@ starring role in 2,000 @,@ 000 films , in 1 @.@ 5 years . \n'
        self.assertEqual(wikitext_detokenize(raw).strip(),
                         'He had a guest-starring role in 2,000,000 films, in 1.5 years.')

    def test_articles_split_on_level1_headings_only(self):
        lines = ['', ' = Alpha = \n', '', ' First para . \n', ' = = Section = = \n', ' Second para . \n',
                 ' = = = Sub = = = \n', ' Third para . \n', ' = Beta = \n', ' Beta para . \n']
        articles = split_wikitext_articles(lines)
        self.assertEqual([t for t, _ in articles], ['Alpha', 'Beta'])
        self.assertEqual(articles[0][1], ['First para.', 'Second para.', 'Third para.'])

    def test_pack_passages_respects_bounds(self):
        paragraphs = ['word ' * 30, 'word ' * 30, 'word ' * 30, 'word ' * 5]
        passages = pack_passages([p.strip() for p in paragraphs], count_words, min_tokens=40, max_tokens=70)
        self.assertTrue(passages)
        for passage in passages:
            self.assertGreaterEqual(count_words(passage), 40)
            self.assertLessEqual(count_words(passage), 70)

    def test_oversize_paragraph_split_into_sentences(self):
        paragraph = ' '.join('Sentence number %d has six words.' % i for i in range(20))
        passages = pack_passages([paragraph], count_words, min_tokens=10, max_tokens=30)
        self.assertTrue(all(count_words(p) <= 30 for p in passages))
        self.assertGreater(len(passages), 1)

    def test_medical_passages_excluded_and_sampling_deterministic(self):
        lines = []
        for a in range(5):
            lines.append(' = Article %d = \n' % a)
            for p in range(4):
                lines.append(' Plain text about trains and rivers number %d . \n' % p * 3)
            lines.append(' The patient had heart disease . \n' * 3)
        r1, s1 = build_wikitext_passages(lines, count_words, 6, 5, 40, seed=42)
        r2, _ = build_wikitext_passages(lines, count_words, 6, 5, 40, seed=42)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 6)
        self.assertGreater(s1['excluded_medical'], 0)
        self.assertFalse(any(is_medical(r['text']) for r in r1))
        self.assertGreaterEqual(len({r['article_title'] for r in r1}), 5)  # round-robin coverage


class DollyTests(unittest.TestCase):
    def make_rows(self, per_category=6):
        rows = []
        for category in DOLLY_CATEGORIES:
            for i in range(per_category):
                rows.append({'instruction': 'Describe item %s %d' % (category, i),
                             'context': 'Some context.' if i % 2 else '',
                             'response': 'A reasonably long answer about the item with several words.',
                             'category': category})
            rows.append({'instruction': 'What is a heart attack %s' % category, 'context': '',
                         'response': 'It is a medical emergency.', 'category': category})
            rows.append(dict(rows[-2]))  # duplicate instruction
        return rows

    def test_record_uses_default_system_prompt_and_context(self):
        rec = build_dolly_chatml_record({'instruction': 'Summarize.', 'context': 'Text.', 'response': 'Ok.'})
        self.assertEqual(rec['messages'][0], {'role': 'system', 'content': QWEN_DEFAULT_SYSTEM_PROMPT})
        self.assertEqual(rec['messages'][1]['content'], 'Summarize.\n\nText.')
        self.assertEqual(rec['messages'][2]['content'], 'Ok.')

    def test_stratified_filtered_deterministic(self):
        rows = self.make_rows()
        recs, stats, _ = build_dolly_set(rows, count_words, 3, 3, 50, 100, seed=42)
        again, _, _ = build_dolly_set(rows, count_words, 3, 3, 50, 100, seed=42)
        self.assertEqual(recs, again)
        self.assertEqual(len(recs), 3 * len(DOLLY_CATEGORIES))
        self.assertEqual(stats['excluded_medical'], len(DOLLY_CATEGORIES))
        self.assertEqual(stats['excluded_duplicate_instruction'], len(DOLLY_CATEGORIES))
        for rec in recs:
            self.assertFalse(is_medical(*(m['content'] for m in rec['messages'])))

    def test_insufficient_category_raises(self):
        with self.assertRaises(ValueError):
            build_dolly_set(self.make_rows(per_category=2), count_words, 3, 3, 50, 100, seed=42)


if __name__ == '__main__':
    unittest.main()
