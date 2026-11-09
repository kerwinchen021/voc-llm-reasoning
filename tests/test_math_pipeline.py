"""Run both evaluation CLIs and build a report using synthetic questions and generations."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.report_math500 import report
from voc_baseline.cli import main as baseline_cli
from voc_baseline.data import Problem
from voc_baseline.inference import FixtureBackend, Generation
from voc_controller.__main__ import main as controller_cli


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("math_verify", "numpy", "matplotlib")),
                     "Install math, controller and analysis extras for the integration test")
class MathPipelineTests(unittest.TestCase):
    def test_fixed_budget_and_frozen_policies_share_a_report(self):
        root = Path(__file__).resolve().parents[1]
        model_dir = root / "artifacts/gain-study-20261109/run/models"
        models = [model_dir / name for name in ("gain-cost-0.1.json", "confidence-0.1.json")]
        metadata = json.loads(models[0].read_text())["collection_manifest"]["model"]

        class SyntheticSolver(FixtureBackend):
            # Exercise the real-model CLI path in a temporary test directory.
            fixture_only = False

            def __init__(self, *args):
                self.metadata = {**metadata, "versions": {"torch": "synthetic"}, "gpu_name": None}

            def generate(self, prefix, max_tokens, seed, *, reasoning, sampling=None):
                if reasoning:
                    text = "2 + 2 = 4"
                elif sampling:
                    text = "STOP"
                else:
                    text = r"\boxed{\frac{1}{2}}"
                return Generation(self.encode(text), text, "length" if reasoning else "eos", 0.0)

        questions = [Problem("synthetic-1", "Divide 1 by 2.", "0.5", "math"),
                     Problem("synthetic-2", "Double 2.", "4", "math")]
        data = {"source": "synthetic fixture", "resolved_revision": "synthetic",
                "ids": [p.id for p in questions]}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            for module in ("voc_baseline.runner", "voc_controller.pipeline"):
                stack.enter_context(patch(module + ".HFBackend", SyntheticSolver))
                stack.enter_context(patch(module + ".load_problems", return_value=(questions, data)))
            baseline = Path(tmp) / "baseline"
            comparison = Path(tmp) / "comparison"
            output = Path(tmp) / "report"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(baseline_cli([
                    "--config", str(root / "configs/math500_full_answer_eval.json"),
                    "--output", str(baseline),
                ]), 0)
                self.assertEqual(controller_cli([
                    "compare", "--config", str(root / "configs/math500_compare.json"),
                    "--models", *map(str, models), "--self-assess", "--output", str(comparison),
                ]), 0)
            rows = report(baseline, comparison, output)
            self.assertEqual(len(rows), 9)
            self.assertTrue(all(r["accuracy"] == .5 for r in rows))
            self.assertTrue((output / "accuracy_cost.png").is_file())
            self.assertTrue((output / "methods.csv").is_file())
