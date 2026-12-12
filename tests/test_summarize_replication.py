import csv
import unittest

from scripts.summarize_replication import CSV_PATH, FULL, RANDOM, V68, pair_attempts, summarize


class ReplicationTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(problem_id=f"q{i}", seed=seed, method=method, model_revision="shared",
                 correct="0", generated_tokens="50", wall_seconds="2",
                 actions='["NATURAL_END"]', prediction="0")
            for i in range(123)
            for seed in ("103303", "103307")
            for method in (V68, RANDOM, FULL)
        ]

    def test_published_replication(self):
        with CSV_PATH.open(encoding="utf-8", newline="") as stream:
            output = " ".join(summarize(csv.DictReader(stream)).split())
        self.assertIn("voc_token_first 102/246 41.46% 393.64 10.533", output)
        self.assertIn("random_stop 101/246 41.06% 400.80 10.246", output)
        self.assertIn("no_early_exit 112/246 45.53% 464.53 12.038", output)
        self.assertIn("voc_token_first 53 STOPs 1 gained 11 lost", output)

    def test_stop_outcomes_match_both_problem_and_seed(self):
        # Stopping helps on the first seed and hurts on the second.
        self.rows[0].update(actions='["STOP"]', correct="1", generated_tokens="10")
        self.rows[3].update(actions='["STOP"]')
        self.rows[5].update(correct="1", prediction="2")
        output = " ".join(summarize(reversed(self.rows)).split())
        self.assertIn("voc_token_first 1/246 0.41% 49.84 2.000", output)
        self.assertIn("voc_token_first minus random_stop +0.41 pp -0.16 tokens", output)
        self.assertIn("voc_token_first 2 STOPs 1 gained 1 lost", output)
        self.assertIn("Lost case q0 seed 103307", output)
        self.assertIn("random_stop 0 STOPs", output)

    def test_incomplete_or_duplicate_pairs_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            pair_attempts(self.rows[1:])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pair_attempts(self.rows + [self.rows[0]])
        with self.assertRaisesRegex(ValueError, "123 questions"):
            pair_attempts(self.rows[6:])

    def test_incompatible_model_or_invalid_cost_fails(self):
        for change in ({"model_revision": "other"}, {"wall_seconds": "nan"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair_attempts([self.rows[0] | change, *self.rows[1:]])
