"""Synthetic MATH grading and dataset-interface checks; no LLM or test-set download."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from voc_baseline.config import DataConfig, load_config
from voc_baseline.data import load_problems
from voc_baseline.grading import ensure_graders, grade_answer


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec("math_verify") is not None,
                     "Install the optional math dependency: pip install -e '.[math]'")
class MathGradingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fail explicitly if the optional evaluator is absent.
        ensure_graders({"math"})

    def test_equivalent_symbolic_answers(self):
        cases = [
            (r"\boxed{\frac{2}{4}}", r"\frac{1}{2}"),
            (r"\boxed{2\sqrt{2}}", r"\sqrt{8}"),
            (r"\boxed{(x+1)^2}", r"x^2+2x+1"),
            (r"\boxed{\{3,1,2\}}", r"\{1,2,3\}"),
            (r"\boxed{\frac{2\pi}{4}}", r"\frac{\pi}{2}"),
            (r"\boxed{0}", "0"),
        ]
        for answer, gold in cases:
            with self.subTest(answer=answer, gold=gold):
                grade = grade_answer(answer, gold, "math")
                self.assertTrue(grade.correct)
                self.assertEqual(grade.status, "ok")

    def test_wrong_answers_are_not_accepted(self):
        cases = [
            (r"\boxed{\frac{1}{3}}", r"\frac{1}{2}"),
            (r"\boxed{-\sqrt{2}}", r"\sqrt{2}"),
            (r"\boxed{x+1}", r"x-1"),
            (r"\boxed{\{1,2\}}", r"\{1,2,3\}"),
            (r"\boxed{(2,1)}", r"(1,2)"),
        ]
        for answer, gold in cases:
            with self.subTest(answer=answer, gold=gold):
                grade = grade_answer(answer, gold, "math")
                self.assertFalse(grade.correct)
                self.assertEqual(grade.status, "ok")

    def test_missing_and_truncated_final_answers(self):
        for text in ("", "I considered 3 but did not finish.", r"\boxed{}", r"\boxed{\frac{1}{"):
            with self.subTest(text=text):
                grade = grade_answer(text, "3", "math")
                self.assertFalse(grade.correct)
                self.assertEqual(grade.status, "invalid_answer")
        self.assertTrue(grade_answer(r"\boxed{1} then \boxed{3}", "3", "math").correct)
        self.assertFalse(grade_answer(r"\boxed{3} then \boxed{", "3", "math").correct)


class MathDataTests(unittest.TestCase):
    def test_math500_columns_and_snapshot_are_preserved(self):
        # Handwritten rows with the upstream column names, not benchmark examples.
        class Rows(list):
            _fingerprint = "synthetic-schema-fixture"

        rows = Rows([
            {"unique_id": "synthetic/algebra/1", "problem": "Expand (x+1)^2.",
             "answer": r"x^2+2x+1", "solution": "Fixture solution, not model input."},
            {"unique_id": "synthetic/algebra/2", "problem": "Simplify sqrt(8).",
             "answer": r"2\sqrt{2}", "solution": "Another fixture solution."},
        ])
        datasets = ModuleType("datasets")
        datasets.load_dataset = Mock(return_value=rows)
        hub = ModuleType("huggingface_hub")
        api = SimpleNamespace(dataset_info=Mock(return_value=SimpleNamespace(sha="frozen-fixture-revision")))
        hub.HfApi = Mock(return_value=api)
        with patch.dict(sys.modules, {"datasets": datasets, "huggingface_hub": hub}):
            problems, metadata = load_problems(DataConfig(
                source="math500", split="test", partition="all",
                revision="requested-fixture-revision", limit=None,
            ))
        datasets.load_dataset.assert_called_once_with(
            "HuggingFaceH4/MATH-500", split="test", revision="frozen-fixture-revision"
        )
        self.assertEqual(metadata["resolved_revision"], "frozen-fixture-revision")
        by_id = {p.id: p for p in problems}
        self.assertEqual(len(by_id), 2)
        for row in rows:
            problem = by_id[f"math500:{row['unique_id']}"]
            self.assertEqual(problem.question, row["problem"])
            self.assertEqual(problem.answer, row["answer"])
            self.assertEqual(problem.grader, "math")
            self.assertNotIn(row["solution"], problem.question)

    def test_full_answer_profile_and_test_split(self):
        config = load_config(ROOT / "configs/math500_full_answer_eval.json")
        self.assertEqual(config.data.source, "math500")
        self.assertEqual(config.data.split, "test")
        self.assertEqual(config.data.partition, "all")
        self.assertEqual(config.answer_budget, 4096)
        self.assertRegex(config.model.revision, r"^[0-9a-f]{40}$")
        config.purpose = "development"
        with self.assertRaises(ValueError):
            config.validate()


if __name__ == "__main__":
    unittest.main()
