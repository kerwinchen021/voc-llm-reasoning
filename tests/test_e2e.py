"""End-to-end tests: runner output -> Zhuowei's scorer.

PipelineE2ETest (always runs): run_math500.main() with a fake Controller feeds score_runs.score() on numeric gold, so the
row format, pairing checks and comparisons are exercised exactly as in the real pipeline.

RealModelE2ETest (opt-in, VOC_E2E=1): downloads/uses Qwen3-0.6B and MATH-500, runs the real v68 controller and two
baselines on one smoke question (inference/smoke3_ids.txt) on CPU, then scores with the real Math-Verify grader.
About 1-2 minutes on a laptop CPU.
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "evaluation" / "zhuowei"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_math500 as rm  # noqa: E402
from score_runs import score  # noqa: E402
from test_run_math500 import FakeController, fake_module  # noqa: E402


class PipelineE2ETest(unittest.TestCase):
    def test_runner_rows_score_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "q.jsonl").write_text('{"id": "g:0", "question": "3"}\n{"id": "g:1", "question": "5"}\n')
            (tmp / "gold.jsonl").write_text('{"id": "g:0", "answer": "3"}\n{"id": "g:1", "answer": "0"}\n')
            (tmp / "ids.txt").write_text("g:0\ng:1\n")
            argv = ["run_math500.py", "--questions", str(tmp / "q.jsonl"), "--out", str(tmp / "runs.jsonl"),
                    "--methods", "voc_balanced", "no_early_exit", "--seeds", "1", "2"]
            with mock.patch.dict(sys.modules, {"voc_controller": fake_module()}), \
                    mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()):
                rm.main()
            _, report = score(str(tmp / "gold.jsonl"), tmp / "ids.txt", tmp / "runs.jsonl", "numeric",
                              baseline="no_early_exit")
        # fake controller answers the question text (3 and 5), baseline answers 0: each gets one question right
        self.assertEqual(report["methods"]["voc_balanced"]["accuracy"], 0.5)
        self.assertEqual(report["methods"]["no_early_exit"]["accuracy"], 0.5)
        self.assertEqual(report["methods"]["voc_balanced"]["attempts"], 4)
        comparison = report["comparisons"][0]
        self.assertEqual((comparison["baseline"], comparison["candidate"]), ("no_early_exit", "voc_balanced"))
        self.assertEqual(comparison["point"]["accuracy_delta_pp"], 0.0)
        self.assertEqual(comparison["point"]["generated_token_savings_pct"], 50.0)   # fake costs: 100 vs 200
        self.assertEqual(comparison["point"]["wall_time_savings_pct"], 50.0)         # 1 s vs 2 s


@unittest.skipUnless(os.environ.get("VOC_E2E") == "1", "set VOC_E2E=1 to run the real-model end-to-end test")
class RealModelE2ETest(unittest.TestCase):
    def test_real_model_one_question(self):
        py = sys.executable
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ids = tmp / "ids.txt"
            ids.write_text((ROOT / "inference/smoke3_ids.txt").read_text().split()[0] + "\n")
            subprocess.run([py, "inference/make_questions.py", "--ids", str(ids), "--out", str(tmp / "q.jsonl")],
                           cwd=ROOT, check=True, capture_output=True)
            subprocess.run([py, "inference/run_math500.py", "--questions", str(tmp / "q.jsonl"), "--out",
                            str(tmp / "runs.jsonl"), "--methods", "voc_balanced", "no_early_exit", "fixed_cap_64",
                            "--seeds", "103303", "--device", os.environ.get("VOC_E2E_DEVICE", "cpu")],
                           cwd=ROOT, check=True, capture_output=True)
            subprocess.run([py, "evaluation/zhuowei/score_runs.py", "--selected-ids", str(ids), "--runs",
                            str(tmp / "runs.jsonl"), "--baseline", "no_early_exit", "--out-dir", str(tmp / "report")],
                           cwd=ROOT, check=True, capture_output=True)
            rows = [json.loads(line) for line in (tmp / "runs.jsonl").read_text().splitlines()]
            report = json.loads((tmp / "report" / "summary.json").read_text())
        self.assertEqual(len(rows), 3)
        by_method = {r["method"]: r for r in rows}
        self.assertLessEqual(by_method["fixed_cap_64"]["answer_tokens"], 64)
        self.assertEqual(by_method["no_early_exit"]["controller_seconds"], 0.0)
        self.assertGreater(by_method["voc_balanced"]["controller_seconds"], 0.0)
        self.assertEqual(len(by_method["voc_balanced"]["policy_score"]), by_method["voc_balanced"]["stop_at"] + 1)
        self.assertEqual(len({r["think_sha"] for r in rows}), 1)                     # all methods share the thinking
        for r in rows:
            self.assertEqual(r["generated_tokens"], r["think_tokens"] + r["answer_tokens"] + r["exit_tokens"])
            self.assertGreater(r["input_tokens"], r["think_tokens"])
        self.assertEqual(set(report["methods"]), {"voc_balanced", "no_early_exit", "fixed_cap_64"})
        self.assertEqual(len(report["comparisons"]), 2)


if __name__ == "__main__":
    unittest.main()
