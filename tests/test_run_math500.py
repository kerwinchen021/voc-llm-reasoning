"""Unit tests for inference/run_math500.py (no torch or model needed: the Controller is faked)."""

import io
import json
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "inference" / "run_math500.py"
sys.path.insert(0, str(ROOT / "inference"))
sys.path.insert(0, str(ROOT / "evaluation" / "zhuowei"))
import run_math500 as rm  # noqa: E402
from score_runs import REQUIRED  # noqa: E402


def fake_result(**overrides):
    result = dict(answer="42", action="stop", stop_at=120, tokens=200, seconds=3.0, generated_tokens=200,
                  input_tokens=450, think_tokens=64, answer_tokens=120, exit_tokens=16, controller_seconds=0.4,
                  text="... reasoning ...")
    result.update(overrides)
    return result


class FakeController:
    """Answers "<question>" for voc modes and "0" for baselines; records every call."""
    instances = []

    def __init__(self, model, weights, mode, device, revision=None, dtype="auto"):
        self.args = dict(model=model, weights=weights, mode=mode, device=device, revision=revision, dtype=dtype)
        self.device, self.dtype, self.mode, self.calls = "cpu", "torch.float32", mode, []
        FakeController.instances.append(self)

    def set_mode(self, mode):
        self.mode = mode

    def solve(self, question, seed, cap, controller):
        self.calls.append((question, seed, cap, controller, self.mode if controller else None))
        answer = question if controller else "0"
        return fake_result(answer=answer, action="stop" if controller else "cap", stop_at=cap // 2,
                           seconds=1.0, controller_seconds=0.1 if controller else 0.0)


class MethodTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rm.parse_method("voc_balanced"), ("balanced", 512))
        self.assertEqual(rm.parse_method("voc_accuracy_first"), ("accuracy_first", 512))
        self.assertEqual(rm.parse_method("no_early_exit"), (None, 512))
        self.assertEqual(rm.parse_method("fixed_cap_256"), (None, 256))
        self.assertEqual(rm.parse_method("fixed_cap_512"), (None, 512))
        for bad in ("voc", "fixed_cap_0", "fixed_cap_513", "fixed_cap_x", "fixed_cap_"):
            with self.assertRaises(ValueError):
                rm.parse_method(bad)

    def test_policy_versions_differ_by_method(self):
        names = ["voc_balanced", "voc_token_first", "no_early_exit", "fixed_cap_256"]
        versions = {rm.policy_version(m, "abc", "def") for m in names}
        self.assertEqual(len(versions), len(names))
        self.assertIn("weights:abc", rm.policy_version("voc_balanced", "abc", "def"))
        self.assertNotIn("weights", rm.policy_version("no_early_exit", "abc", "def"))

    def test_file_sha(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"abc"); f.flush()
            self.assertEqual(rm.file_sha(f.name), "ba7816bf8f01")
            self.assertEqual(len(rm.file_sha(f.name, 64)), 64)


class CodeVersionTest(unittest.TestCase):
    def run_with(self, side_effect):
        with mock.patch.object(rm.subprocess, "run", side_effect=side_effect):
            return rm.code_version()

    def test_clean_and_dirty(self):
        head = types.SimpleNamespace(stdout="abc123def456\n")
        self.assertEqual(self.run_with([head, types.SimpleNamespace(stdout="")]), "abc123def456")
        self.assertEqual(self.run_with([head, types.SimpleNamespace(stdout=" M inference/x.py\n")]), "abc123def456+dirty")

    def test_failures(self):
        self.assertEqual(self.run_with(OSError("no git")), "unknown")
        self.assertEqual(self.run_with(subprocess.CalledProcessError(128, "git")), "unknown")

    def test_real_repository(self):
        self.assertRegex(rm.code_version(), r"^([0-9a-f]{12}(\+dirty)?|unknown)$")


class RecordTest(unittest.TestCase):
    def test_has_scorer_fields(self):
        row = rm.to_record("math500:test/x.json", "voc_balanced", 103303, fake_result(), "rev", "v", "mps")
        self.assertTrue(set(REQUIRED) <= set(row))
        self.assertEqual(row["final_answer"], "\\boxed{42}")
        self.assertEqual(row["actions"], ["CONTINUE x120", "STOP"])
        self.assertEqual((row["generated_tokens"], row["input_tokens"], row["device"]), (200, 450, "mps"))

    def test_missing_answer_is_empty_string(self):
        row = rm.to_record("q", "no_early_exit", 1, fake_result(answer=None, action="cap"), "rev", "v", "cpu")
        self.assertEqual(row["final_answer"], "")
        self.assertEqual(row["actions"][-1], "CAP")

    def test_controller_seconds_never_exceeds_wall(self):
        row = rm.to_record("q", "voc_balanced", 1, fake_result(seconds=1.0, controller_seconds=1.5), "r", "v", "cpu")
        self.assertEqual(row["controller_seconds"], 1.0)


class FileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_read_questions(self):
        path = self.dir / "q.jsonl"
        path.write_text('{"problem_id": "a", "problem": "P1"}\n\n{"id": "b", "question": "P2"}\n')
        self.assertEqual(rm.read_questions(path), [("a", "P1"), ("b", "P2")])
        self.assertEqual(rm.read_questions(path, limit=1), [("a", "P1")])
        path.write_text('{"id": "a", "question": "x"}\n{"id": "a", "question": "y"}\n')
        with self.assertRaises(ValueError):
            rm.read_questions(path)

    def test_done_keys(self):
        path = self.dir / "runs.jsonl"
        self.assertEqual(rm.done_keys(path), set())
        path.write_text('{"method": "m", "problem_id": "a", "seed": 1}\n\n')
        self.assertEqual(rm.done_keys(path), {("m", "a", 1)})

    def test_done_keys_drops_incomplete_last_line(self):
        path = self.dir / "runs.jsonl"
        path.write_text('{"method": "m", "problem_id": "a", "seed": 1}\n{"method": "m", "prob')
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(rm.done_keys(path), {("m", "a", 1)})
        self.assertIn("incomplete", err.getvalue())
        self.assertEqual(path.read_text(), '{"method": "m", "problem_id": "a", "seed": 1}\n')
        path.write_text('{"method": "m"')                    # only a partial line
        with redirect_stderr(io.StringIO()):
            self.assertEqual(rm.done_keys(path), set())
        self.assertEqual(path.read_text(), "")


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.questions = self.dir / "q.jsonl"
        self.questions.write_text('{"problem_id": "a", "problem": "1"}\n{"problem_id": "b", "problem": "2"}\n')
        self.out = self.dir / "sub" / "runs.jsonl"
        FakeController.instances = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra, use_runpy=False):
        argv = ["run_math500.py", "--questions", str(self.questions), "--out", str(self.out)] + list(extra)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {"voc_controller": types.SimpleNamespace(
                Controller=FakeController)}))
            stack.enter_context(mock.patch.object(sys, "argv", argv))
            err = stack.enter_context(redirect_stderr(io.StringIO()))
            if use_runpy:
                runpy.run_path(str(SCRIPT), run_name="__main__")
            else:
                rm.main()
        return err.getvalue()

    def rows(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_full_run_then_resume(self):
        log = self.run_main("--methods", "voc_token_first", "fixed_cap_128", "--seeds", "7", "11",
                            "--device", "cpu", "--dtype", "float32")
        rows = self.rows()
        self.assertEqual(len(rows), 2 * 2 * 2)
        self.assertEqual([(r["problem_id"], r["seed"], r["method"]) for r in rows[:4]],
                         [("a", 7, "voc_token_first"), ("a", 7, "fixed_cap_128"),
                          ("a", 11, "voc_token_first"), ("a", 11, "fixed_cap_128")])
        ctl = FakeController.instances[0]
        self.assertEqual(ctl.args["revision"], "c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertEqual((ctl.args["device"], ctl.args["dtype"]), ("cpu", "float32"))
        self.assertIn(("1", 7, 512, True, "token_first"), ctl.calls)
        self.assertIn(("1", 7, 128, False, None), ctl.calls)
        self.assertEqual(rows[0]["device"], "cpu/float32")
        self.assertIn("8 runs to do", log)
        log = self.run_main("--methods", "voc_token_first", "fixed_cap_128", "--seeds", "7", "11")
        self.assertIn("0 runs to do (8 already", log)
        self.assertEqual(len(FakeController.instances), 1)  # nothing to do: the model is never loaded
        self.assertEqual(len(self.rows()), 8)

    def test_limit_and_revision(self):
        self.run_main("--methods", "no_early_exit", "--seeds", "1", "--limit", "1", "--revision", "r9")
        self.assertEqual([r["problem_id"] for r in self.rows()], ["a"])
        self.assertEqual(self.rows()[0]["model_revision"], "r9")

    def test_unknown_method_fails_before_loading(self):
        with self.assertRaises(ValueError):
            self.run_main("--methods", "voc_balanced", "nonsense")
        self.assertEqual(FakeController.instances, [])

    def test_module_entry_point(self):
        self.run_main("--methods", "voc_balanced", "--seeds", "3", use_runpy=True)
        self.assertEqual(len(self.rows()), 2)


if __name__ == "__main__":
    unittest.main()
