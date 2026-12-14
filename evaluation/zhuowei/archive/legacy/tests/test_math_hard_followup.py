import tempfile
import unittest
from pathlib import Path

from scripts.report_math500_hard_followup import VOC, RESTART, archive, checked_bytes, contrast


class HardFollowupTests(unittest.TestCase):
    @staticmethod
    def row(q, method, action, accuracy, tokens, seconds):
        return dict(problem_id=q, method=method, action=action, accuracy=accuracy,
                    mean_generated_tokens=tokens, mean_solver_seconds=seconds)

    def test_paired_question_means_and_shared_outcomes(self):
        inputs = [self.row("q1", RESTART, "RESTART", 0.5, 20, 2),
                  self.row("q2", VOC, "STOP", 1.0, 10, 1),
                  self.row("q1", VOC, "RESTART", 0.5, 20, 2.02),
                  self.row("q2", RESTART, "RESTART", 0.5, 30, 3)]
        stats = contrast(inputs, {"q1", "q2"})
        self.assertEqual((stats["questions"], stats["action_disagreements"], stats["higher_score"],
                          stats["lower_score"], stats["same_score"]), (2, 1, 1, 0, 1))
        self.assertEqual(stats["paired"]["accuracy"]["mean_difference"], .25)
        self.assertEqual(stats["paired"]["full_generated_tokens"]["mean_difference"], -10)
        self.assertAlmostEqual(stats["paired"]["full_solver_s"]["mean_difference"], -.99)
        self.assertEqual(stats["paired"]["accuracy"]["bootstrap_95"]["low"], 0)
        with self.assertRaisesRegex(ValueError, "Repeated"):
            contrast(inputs + [inputs[0]], {"q1","q2"})
        with self.assertRaisesRegex(ValueError, "Missing"):
            contrast(inputs[:-1], {"q1","q2"})

    def test_archived_bytes_have_reproducible_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            raw=root/"raw.jsonl"
            raw.write_bytes(b'{"a":1}\n')
            expected=archive(root/"first.tar.gz", {"baseline-1/records.jsonl":raw})
            self.assertEqual(checked_bytes(raw,expected["baseline-1/records.jsonl"]),raw.read_bytes())
            archive(root/"second.tar.gz", {"baseline-1/records.jsonl":raw})
            self.assertEqual((root/"first.tar.gz").read_bytes(),(root/"second.tar.gz").read_bytes())
            raw.write_bytes(b'{"a":0}\n')
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                checked_bytes(raw,expected["baseline-1/records.jsonl"])
