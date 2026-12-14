import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from scripts.report_math500 import report
from voc_controller.compare import comparison_input_hashes


class MathReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.baseline, self.comparison, self.output = (root / name for name in ("baseline", "comparison", "report"))
        self.baseline.mkdir()
        self.comparison.mkdir()
        model = dict(model_id="example", resolved_revision="abc", dtype="float16", device="cuda",
                     chat_template_sha256="template", versions={"torch": "example"})
        data = dict(source="math500", split="test", partition="all")
        config = dict(purpose="evaluation", backend="hf", data=data, sampling={"temperature": .6},
                      seeds=[42], reasoning_budgets=[256], answer_budget=4096)
        base = dict(status="complete", model=model, dataset={"ids": ["q1", "q2"], "resolved_revision": "data"},
                    prompt_template="prompt", versions={"math-verify": "0.9.0"})
        self.save(self.baseline, "manifest", dict(base, config=config))
        self.save(self.comparison, "manifest", dict(base, run_config=config, graders=["math"], purpose="compare",
                                                    frozen_models={"VoC": {"family": "gain"}}, settings={"repeats": 2}))
        records = [dict(problem_id=f"q{i}", seed=42, reasoning_budget=256, fixture_only=False,
                        grader="math", correct=i == 1, status="ok" if i == 1 else "invalid_answer",
                        cost=dict(complete=True, generated_tokens=i * 100, solver_s=i * 1.0)) for i in (1, 2)]
        self.lines(self.baseline, "records", records)
        self.lines(self.comparison, "states", [dict(state={"problem_id": f"q{i}"}) for i in (1, 2)])
        for name in ("errors", "rollouts"):
            self.lines(self.comparison, name, [])
        points = [dict(name=name, questions=2, accuracy=.75, mean_full_generated_tokens=210,
                       mean_full_solver_s=2.5, mean_tool_calls=0, mean_tool_s=0,
                       mean_controller_s=.01 if name == "VoC" else 0)
                  for name in ("CONTINUE_ELSE_STOP", "VoC")]
        self.save(self.comparison, "summary", dict(saved_questions=2, planned_questions=2, fixture_only=False,
                                                   score_ready_for_reporting=True, policies=points,
                                                   inputs_sha256=comparison_input_hashes(self.comparison)))

    def save(self, directory, name, data):
        (directory / (name + ".json")).write_text(json.dumps(data))

    def lines(self, directory, name, data):
        (directory / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in data))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Install .[analysis] to render the figure")
    def test_report_includes_all_questions_and_raw_costs(self):
        report(self.baseline, self.comparison, self.output)
        with (self.output / "methods.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 3)
        self.assertEqual(float(rows[0]["accuracy"]), .5)
        self.assertEqual(float(rows[0]["mean_generated_tokens"]), 150)
        self.assertEqual(float(rows[0]["mean_solver_seconds"]), 1.5)
        self.assertTrue((self.output / "accuracy_cost.png").read_bytes().startswith(b"\x89PNG"))
        self.assertEqual(json.loads((self.output / "inputs.json").read_text())["questions"], 2)

    def test_incompatible_grader_and_duplicate_attempts_are_rejected(self):
        path = self.comparison / "manifest.json"
        original = path.read_text()
        changed = json.loads(original)
        changed["versions"]["math-verify"] = "other"
        path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "grader version"):
            report(self.baseline, self.comparison, self.output)
        path.write_text(original)
        records = self.baseline / "records.jsonl"
        records.write_text(records.read_text().splitlines()[0] + "\n" + records.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate baseline record"):
            report(self.baseline, self.comparison, self.output)
        self.assertFalse(self.output.exists())

    def test_report_rejects_a_summary_from_other_rollouts(self):
        (self.comparison / "rollouts.jsonl").write_text('{"state_id":"different-run"}\n')
        with self.assertRaisesRegex(ValueError, "comparison inputs"):
            report(self.baseline, self.comparison, self.output)
        self.assertFalse(self.output.exists())
