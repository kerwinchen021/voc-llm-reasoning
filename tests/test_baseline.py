from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from voc_baseline.config import DataConfig, RunConfig, load_config
from voc_baseline.cli import main
from voc_baseline.data import Problem, load_problems, partition_for
from voc_baseline.grading import extract_answer, grade_answer, numeric_value
from voc_baseline.inference import FixtureBackend, Generation, resolve_dtype
from voc_baseline.runner import run, solve, summarize


ROOT = Path(__file__).resolve().parents[1]


class DtypeTests(unittest.TestCase):
    def test_t4_emulation_does_not_select_bfloat16(self):
        cuda = SimpleNamespace(
            device=Mock(return_value=contextlib.nullcontext()),
            is_bf16_supported=Mock(side_effect=lambda including_emulation=True: including_emulation),
        )
        self.assertEqual(resolve_dtype(SimpleNamespace(cuda=cuda), "cuda:0", "auto"), "float16")
        cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        cuda.device.assert_called_once_with("cuda:0")

    def test_native_bfloat16_and_explicit_override(self):
        cuda = SimpleNamespace(device=Mock(return_value=contextlib.nullcontext()),
                               is_bf16_supported=Mock(return_value=True))
        torch = SimpleNamespace(cuda=cuda)
        self.assertEqual(resolve_dtype(torch, "cuda:1", "auto"), "bfloat16")
        self.assertEqual(resolve_dtype(torch, "cuda:1", "float16"), "float16")
        self.assertEqual(resolve_dtype(torch, "cpu", "auto"), "float32")
        self.assertEqual(resolve_dtype(torch, "mps", "auto"), "float16")
        self.assertEqual(cuda.is_bf16_supported.call_count, 1)


class AnswerTests(unittest.TestCase):
    def test_signed_fraction_equivalence(self):
        cases = [
            (r"\boxed{\frac{1}{-2}}", "-0.5"),
            (r"\boxed{-\frac{-1}{2}}", "0.5"),
            (r"\boxed{\frac{-1}{-2}}", "0.5"),
            (r"\boxed{- \dfrac{ -1 }{ -2 }}", "-0.5"),
            (r"\boxed{1 / -2}", "-0.5"),
            (r"\boxed{-1/-2}", "0.5"),
        ]
        for prediction, gold in cases:
            with self.subTest(prediction=prediction):
                grade = grade_answer(prediction, gold, "numeric")
                self.assertTrue(grade.correct)
                self.assertEqual(grade.status, "ok")

    def test_invalid_fractions_stay_invalid(self):
        for prediction in (r"\boxed{\frac{1}{0}}", r"\boxed{-\frac{-1}{0}}", r"\boxed{1/-0}", r"\boxed{1 / 2 / 3}"):
            with self.subTest(prediction=prediction):
                self.assertEqual(grade_answer(prediction, "1", "numeric").status, "invalid_answer")

    def test_numeric_equivalence_and_zero(self):
        for prediction, gold in [(r"\boxed{\frac{1}{2}}", "0.5"), (r"\boxed{1,234,567}", "1234567"), ("0", "0"), (r"\boxed{-2.5}", "-5/2")]:
            with self.subTest(prediction=prediction):
                self.assertTrue(grade_answer(prediction, gold, "numeric").correct)

    def test_nested_last_box_and_truncation(self):
        self.assertEqual(extract_answer(r"\boxed{1} then \boxed{\frac{2}{3}}"), r"\frac{2}{3}")
        self.assertIsNone(extract_answer(r"\boxed{4} then \boxed{\frac{2}{"))

    def test_do_not_extract_incidental_reasoning_numbers(self):
        self.assertEqual(grade_answer("I tried 42 but did not finish.", "42", "numeric").status, "invalid_answer")
        self.assertFalse(grade_answer(r"\boxed{7}", "8", "numeric").correct)
        self.assertEqual(grade_answer(r"\boxed{1/0}", "4", "numeric").status, "invalid_answer")
        with self.assertRaises(ValueError):
            numeric_value("1,2")


class CapturingBackend(FixtureBackend):
    def __init__(self, fail_final=False, finish="length"):
        self.calls = []
        self.fail_final = fail_final
        self.finish = finish

    def generate(self, prefix, max_tokens, seed, *, reasoning):
        self.calls.append((list(prefix), max_tokens, seed, reasoning))
        if reasoning:
            return Generation([101, 102], "reason", self.finish, 0.25)
        if self.fail_final:
            raise RuntimeError("Simulated model failure")
        return Generation([201, 202, 203], r"\boxed{4}", "eos", 0.1)


class SolverTests(unittest.TestCase):
    problem = Problem("p1", "What is 2 + 2?", "4", "numeric")

    def test_finalization_uses_exact_prefix_and_costs_both_calls(self):
        backend = CapturingBackend()
        row = solve(backend, self.problem, 8, 16, 42)
        first, second = backend.calls
        self.assertEqual(second[0], first[0] + [101, 102] + row["finalization_token_ids"])
        self.assertEqual((first[1], second[1]), (8, 16))
        self.assertEqual(row["cost"]["generated_tokens"], 5)
        self.assertEqual(row["cost"]["input_tokens_submitted"], len(first[0]) + len(second[0]))
        self.assertAlmostEqual(row["cost"]["inference_s_completed_calls"], 0.35)
        self.assertTrue(row["correct"])
        # Changing gold changes the score, never the model inputs or RNG seeds.
        other = CapturingBackend()
        wrong = solve(other, Problem("p1", self.problem.question, "99999", "numeric"), 8, 16, 42)
        self.assertEqual(backend.calls, other.calls)
        self.assertFalse(wrong["correct"])

    def test_failure_is_retained_with_partial_cost(self):
        backend = CapturingBackend(fail_final=True)
        row = solve(backend, self.problem, 8, 16, 42)
        self.assertEqual(row["status"], "runtime_error")
        self.assertFalse(row["correct"])
        self.assertFalse(row["cost"]["complete"])
        self.assertEqual(row["cost"]["generated_tokens"], 2)
        self.assertEqual(row["cost"]["inference_calls"], 2)

    def test_premature_eos_does_not_append_after_end_of_turn(self):
        backend = CapturingBackend(finish="eos")
        row = solve(backend, self.problem, 8, 16, 42)
        self.assertEqual(row["status"], "premature_eos")
        self.assertEqual(len(backend.calls), 1)
        self.assertIsNone(row["answer"])

    def test_actual_generated_budget_limits(self):
        for budget in (1, 8, 64):
            row = solve(FixtureBackend(), self.problem, budget, 3, 42)
            self.assertLessEqual(len(row["reasoning"]["token_ids"]), budget)
            self.assertLessEqual(len(row["answer"]["token_ids"]), 3)
            self.assertEqual(row["status"], "invalid_answer")

    def test_failures_are_in_accuracy_denominator(self):
        good = solve(CapturingBackend(), self.problem, 8, 16, 42)
        failed = solve(CapturingBackend(fail_final=True), self.problem, 8, 16, 43)
        config = RunConfig(reasoning_budgets=[8], seeds=[42, 43])
        summary = summarize([good, failed], config, expected_per_budget=2)[0]
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["runtime_errors"], 1)
        self.assertEqual(summary["fully_measured_attempts"], 1)
        self.assertFalse(summary["score_ready_for_reporting"])

    def test_incomplete_run_not_ready_for_reporting(self):
        good = solve(CapturingBackend(), self.problem, 8, 16, 42)
        self.assertFalse(summarize([good], RunConfig(reasoning_budgets=[8]), 20)[0]["score_ready_for_reporting"])


class DataAndRunTests(unittest.TestCase):
    def test_cli_limit_override_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "run"
            code = main(["--config", str(ROOT / "configs/fixture.json"), "--limit", "1", "--output", str(output)])
            self.assertEqual(code, 0)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["config"]["data"]["limit"], 1)
            self.assertEqual(manifest["expected_attempts"], 3)

    def test_question_partition_is_independent_of_ids_and_whitespace(self):
        self.assertEqual(partition_for("a  b\n c"), partition_for("a b c"))
        data = DataConfig(source="jsonl", path=str(ROOT / "examples/toy.jsonl"), split="development", partition="all", limit=None)
        first, _ = load_problems(data)
        second, _ = load_problems(data)
        self.assertEqual(first, second)
        data.partition = "train"
        train, _ = load_problems(data)
        self.assertTrue(all(partition_for(p.question) == "train" for p in train))

    def test_test_data_and_fixture_are_separated(self):
        for config in (
            RunConfig(data=DataConfig(split="test", partition="all")),
            RunConfig(data=DataConfig(source="math500", split="test", partition="all")),
            RunConfig(backend="fixture"),
            RunConfig(reasoning_budgets=[512, 512]),
            RunConfig(reasoning_budgets=[True]),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.validate()

    def test_end_to_end_fixture_and_existing_output_protection(self):
        config = load_config(ROOT / "configs/fixture.json")
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory) / "run"
            result = run(config, output)
            rows = [json.loads(line) for line in (output / "records.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 9)
            expected_ids = {"toy-correct", "toy-wrong", "toy-invalid"}
            for budget in config.reasoning_budgets:
                subset = [r for r in rows if r["reasoning_budget"] == budget]
                self.assertEqual({r["problem_id"] for r in subset}, expected_ids)
            for summary in result["summary"]:
                self.assertAlmostEqual(summary["accuracy"], 1 / 3)
                self.assertEqual(summary["invalid_answers"], 1)
                self.assertEqual(summary["fully_measured_attempts"], 3)
                self.assertFalse(summary["score_ready_for_reporting"])
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["attempts_written"], manifest["expected_attempts"])
            self.assertTrue(manifest["model"]["not_an_experiment"])
            self.assertTrue((output / "summary.csv").exists())
            before = (output / "records.jsonl").read_bytes()
            with self.assertRaises(ValueError):
                run(config, output)
            self.assertEqual(before, (output / "records.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main()
