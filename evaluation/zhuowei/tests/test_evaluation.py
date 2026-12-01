import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_runs import score  # noqa: E402


class PairedReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.gold = root / "gold.jsonl"
        self.ids = root / "ids.txt"
        self.runs = root / "runs.jsonl"
        self.gold.write_text('{"id":"gsm8k:0","answer":"3"}\n{"id":"gsm8k:1","answer":"5"}\n')
        self.ids.write_text("gsm8k:0\ngsm8k:1\n")
        self.rows = []
        for method, answer1, tokens, seconds in (
            ("fixed", "4", 100, 10.0),
            ("controller", "5", 70, 8.0),
        ):
            for question, answer in (("gsm8k:0", "3"), ("gsm8k:1", answer1)):
                for seed in (7, 11):
                    self.rows.append({
                        "problem_id": question, "method": method, "seed": seed,
                        "final_answer": "\\boxed{" + answer + "}",
                        "generated_tokens": tokens, "input_tokens": 50,
                        "wall_seconds": seconds, "controller_seconds": 0.1 if method == "controller" else 0.0,
                        "model_revision": "frozen-model-sha", "policy_version": method + "-v1",
                        "actions": ["STOP"],
                    })
        self.save()

    def tearDown(self):
        self.temp.cleanup()

    def save(self):
        self.runs.write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def test_paired_accuracy_and_cost(self):
        attempts, report = score(self.gold, self.ids, self.runs, "numeric", "fixed")
        self.assertEqual(len(attempts), 8)
        self.assertEqual(report["methods"]["fixed"]["accuracy"], 0.5)
        self.assertEqual(report["methods"]["controller"]["accuracy"], 1.0)
        delta = report["comparisons"][0]["point"]
        self.assertEqual(delta["accuracy_delta_pp"], 50.0)
        self.assertAlmostEqual(delta["generated_token_savings_pct"], 30.0)
        self.assertAlmostEqual(delta["wall_time_savings_pct"], 20.0)

    def test_missing_pair_fails(self):
        self.rows.pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "same question/seed pairs"):
            score(self.gold, self.ids, self.runs, "numeric", "fixed")

    def test_duplicate_pair_fails(self):
        self.rows.append(dict(self.rows[0]))
        self.save()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score(self.gold, self.ids, self.runs, "numeric", "fixed")

    def test_model_revision_mismatch_fails(self):
        self.rows[-1]["model_revision"] = "changed-model"
        self.save()
        with self.assertRaisesRegex(ValueError, "different reasoner"):
            score(self.gold, self.ids, self.runs, "numeric", "fixed")


if __name__ == "__main__":
    unittest.main()
