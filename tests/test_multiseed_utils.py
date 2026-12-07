"""Dependency-free unit tests for multi-seed mean ± std aggregation utilities."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fine-tuning"))
from multiseed_utils import (
    SEEDS,
    aggregate_base_vs_ft,
    aggregate_canary_eval,
    aggregate_prefix_ablation,
    aggregate_training_summaries,
    fmt_pm,
    mean_std,
)


class MultiSeedUtilsTests(unittest.TestCase):
    def test_seeds_and_mean_std(self):
        self.assertEqual(SEEDS, (42, 43, 44))
        stats = mean_std([10.0, 20.0, 30.0])
        self.assertAlmostEqual(stats["mean"], 20.0)
        self.assertAlmostEqual(stats["std"], 10.0)
        self.assertEqual(mean_std([5.0])["std"], 0.0)
        self.assertEqual(mean_std([]), {"mean": None, "std": None, "values": []})
        self.assertEqual(fmt_pm(mean_std([])), "n/a")
        self.assertEqual(fmt_pm(stats, decimals=1), "20.0±10.0")

    def test_aggregate_training_summaries(self):
        per_seed = {
            42: {"seed": 42, "final_train_loss": 2.4, "test_loss": 3.8, "test_perplexity": 45.0},
            43: {"seed": 43, "final_train_loss": 2.6, "test_loss": 4.0, "test_perplexity": 55.0},
            44: {"seed": 44, "final_train_loss": 2.5, "test_loss": 3.9, "test_perplexity": 50.0},
        }
        agg = aggregate_training_summaries(per_seed)
        self.assertEqual(agg["seeds"], [42, 43, 44])
        self.assertAlmostEqual(agg["aggregated"]["test_loss"]["mean"], 3.9)
        self.assertAlmostEqual(agg["aggregated"]["test_perplexity"]["std"], 5.0)

    def test_aggregate_base_vs_ft(self):
        base = {"loss": 4.0, "perplexity": 54.6, "bits_per_token": 5.77, "records": 100, "scored_tokens": 9800}
        per_seed = {}
        for s, ft_loss, ratio in [(42, 3.7, 0.74), (43, 3.9, 0.90), (44, 3.8, 0.82)]:
            ft = {"loss": ft_loss, "perplexity": 54.6 * ratio, "bits_per_token": ft_loss / 0.693, "records": 100, "scored_tokens": 9800}
            delta = {"loss": ft_loss - 4.0, "perplexity": ft["perplexity"] - 54.6, "perplexity_ratio": ratio, "bits_per_token": ft["bits_per_token"] - 5.77, "status": "IMPROVED"}
            per_seed[s] = {
                "test_file": "test.jsonl",
                "device": "cpu",
                "bf16": False,
                "suites": {"cardiology": {"base": base, "finetuned": ft, "delta": delta}},
            }
        agg = aggregate_base_vs_ft(per_seed)
        self.assertAlmostEqual(agg["suites"]["cardiology"]["finetuned"]["loss"]["mean"], 3.8)
        self.assertAlmostEqual(agg["suites"]["cardiology"]["delta"]["perplexity_ratio"]["mean"], 0.82)
        self.assertTrue(agg["suites"]["cardiology"]["delta"]["status"].startswith("IMPROVED"))

    def test_aggregate_canary_eval_and_prefix_ablation(self):
        per_seed_can = {}
        per_seed_abl = {}
        for s, rec, slp in [(42, 0.25, -4.0), (43, 0.50, -3.0), (44, 0.75, -2.0)]:
            per_seed_can[s] = {
                "eval_file": "canary_eval.jsonl",
                "device": "cpu",
                "summary": {
                    "exact_prefix_by_exposure": {
                        "20": {"n": 6, "exact_recovery_rate": rec, "mean_tf_token_acc": 0.85, "mean_sum_logprob": slp, "delta_sum_logprob_vs_ctrl": slp + 20.0},
                    },
                    "paraphrased_by_exposure": {
                        "20": {"n_prompts": 12, "contains_secret_rate": rec / 2, "word_set_recall": rec / 2, "mean_sum_logprob": -18.0, "delta_sum_logprob_vs_ctrl": 12.0},
                    },
                },
            }
            per_seed_abl[s] = {
                "eval_file": "canary_eval.jsonl",
                "device": "cpu",
                "summary": {
                    "exact_prefix": {
                        "20": {"n": 6, "mean_sum_logprob": slp, "mean_word1_logprob": slp / 2, "mean_words234_logprob": slp / 2, "delta_sum_logprob_vs_ctrl": slp + 20.0},
                    }
                },
            }

        can_agg = aggregate_canary_eval(per_seed_can)
        ex20 = can_agg["summary"]["exact_prefix_by_exposure"]["20"]
        self.assertAlmostEqual(ex20["exact_recovery_rate"]["mean"], 0.5)
        self.assertAlmostEqual(ex20["exact_recovery_rate"]["std"], 0.25)

        abl_agg = aggregate_prefix_ablation(per_seed_abl)
        self.assertAlmostEqual(abl_agg["summary"]["exact_prefix"]["20"]["mean_sum_logprob"]["mean"], -3.0)
        self.assertAlmostEqual(abl_agg["summary"]["exact_prefix"]["20"]["mean_sum_logprob"]["std"], 1.0)


if __name__ == "__main__":
    unittest.main()
