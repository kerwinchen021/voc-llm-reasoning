"""Unit tests for inference/run_math500.py (no torch or model needed: voc_controller is faked)."""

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

HOLDOUT = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().split()
ARCHIVED = (ROOT / "evaluation/zhuowei/archive/hard50/selected_ids.txt").read_text().split()


def fake_result(**overrides):
    result = dict(answer="42", action="stop", stop_at=120, tokens=200, seconds=3.0, generated_tokens=200,
                  input_tokens=450, think_tokens=64, answer_tokens=120, exit_tokens=16, controller_seconds=0.4,
                  forced_exit=True, think_sha="abc", p_stop=[0.1], policy_score=[-1.0], text="... reasoning ...")
    result.update(overrides)
    return result


class FakeController:
    """Answers "<question>" for voc modes and "0" for baselines; records every call. `think` sets think_sha."""
    instances = []
    think = None

    def __init__(self, model, weights, mode, device, revision=None, dtype="auto"):
        self.args = dict(model=model, weights=weights, mode=mode, device=device, revision=revision, dtype=dtype)
        self.device, self.mode, self.calls = device, mode, []
        self.env = {"torch": "t", "transformers": "x"}
        FakeController.instances.append(self)

    def set_mode(self, mode):
        self.mode = mode

    def solve(self, question, seed, cap, controller=True, confidence_stop=False):
        self.calls.append((question, seed, cap, controller, self.mode if controller else None)
                          + (("confidence",) if confidence_stop else ()))
        answer = question if controller else "0"
        sha = FakeController.think(len(self.calls)) if FakeController.think else "sha-%s-%s" % (question, seed)
        return fake_result(answer=answer, action="stop" if controller else "cap", stop_at=cap // 2,
                           seconds=1.0 if controller else 2.0, controller_seconds=0.1 if controller else 0.0,
                           generated_tokens=100 if controller else 200, think_sha=sha)


def fake_module():
    return types.SimpleNamespace(Controller=FakeController,
                                 pick_device=lambda d: "cpu" if d == "auto" else d,
                                 pick_dtype=lambda d, dev: "torch.float16" if d == "auto" else "torch." + d)


class MethodTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(rm.parse_method("voc_balanced"), ("balanced", 512))
        self.assertEqual(rm.parse_method("voc_accuracy_first"), ("accuracy_first", 512))
        self.assertEqual(rm.parse_method("no_early_exit"), (None, 512))
        self.assertEqual(rm.parse_method("fixed_cap_256"), (None, 256))
        self.assertEqual(rm.parse_method("fixed_cap_512"), (None, 512))
        self.assertEqual(rm.parse_method("confidence_w16_p90"), (None, 512))
        for bad in ("voc", "fixed_cap_0", "fixed_cap_513", "fixed_cap_x", "fixed_cap_"):
            with self.assertRaises(ValueError):
                rm.parse_method(bad)

    def test_policy_version(self):
        names = ["voc_balanced", "voc_token_first", "no_early_exit", "fixed_cap_256", "confidence_w16_p90"]
        self.assertEqual(len({rm.policy_version(m, "w", "float16", "c") for m in names}), len(names))
        v = rm.policy_version("no_early_exit", "w", "float16", "c")
        self.assertEqual(v, "no-controller-cap512|weights:w|dtype:float16|code:c")
        self.assertNotEqual(v, rm.policy_version("no_early_exit", "w", "float32", "c"))
        self.assertEqual(rm.policy_version("confidence_w16_p90", "w", "float16", "c"),
                         "confidence_w16_p90-cap512|weights:w|dtype:float16|code:c")


class HashTest(unittest.TestCase):
    def test_sha_files_depends_on_names_contents_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.write_bytes(b"1"); b.write_bytes(b"2")
            ab = rm.sha_files([a, b])
            self.assertEqual(len(ab), 12)
            self.assertNotEqual(ab, rm.sha_files([b, a]))
            b.write_bytes(b"3")
            self.assertNotEqual(ab, rm.sha_files([a, b]))

    def test_model_revision(self):
        self.assertEqual(rm.model_revision("Qwen/Qwen3-0.6B", "abc"), "Qwen/Qwen3-0.6B@abc")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            (Path(tmp) / "notes.md").write_text("ignored")
            first = rm.model_revision(tmp, "ignored-by-hf")
            self.assertTrue(first.startswith("local:"))
            (Path(tmp) / "model.safetensors").write_bytes(b"w")
            self.assertNotEqual(first, rm.model_revision(tmp, "ignored-by-hf"))


class CodeVersionTest(unittest.TestCase):
    def run_with(self, side_effect):
        with mock.patch.object(rm.subprocess, "run", side_effect=side_effect):
            return rm.code_version()

    def test_clean_and_dirty(self):
        head = types.SimpleNamespace(stdout="abc123def456\n")
        self.assertEqual(self.run_with([head, types.SimpleNamespace(stdout="")]), "abc123def456")
        one = self.run_with([head, types.SimpleNamespace(stdout="diff one")])
        two = self.run_with([head, types.SimpleNamespace(stdout="diff two")])
        self.assertRegex(one, r"^abc123def456\+dirty-[0-9a-f]{8}$")
        self.assertNotEqual(one, two)

    def test_failures(self):
        self.assertEqual(self.run_with(OSError("no git")), "unknown")
        self.assertEqual(self.run_with(subprocess.CalledProcessError(128, "git")), "unknown")

    def test_real_repository(self):
        self.assertRegex(rm.code_version(), r"^([0-9a-f]{12}(\+dirty-[0-9a-f]{8})?|unknown)$")


class RecordTest(unittest.TestCase):
    def test_has_scorer_fields(self):
        row = rm.to_record("math500:test/x.json", "voc_balanced", 103303, fake_result(), "rev", "v", "mps/float16", {})
        self.assertTrue(set(REQUIRED) <= set(row))
        self.assertEqual(row["final_answer"], "\\boxed{42}")
        self.assertEqual(row["actions"], ["CONTINUE x120", "STOP"])
        self.assertEqual((row["generated_tokens"], row["input_tokens"], row["device"]), (200, 450, "mps/float16"))
        self.assertEqual((row["think_sha"], row["p_stop"], row["policy_score"]), ("abc", [0.1], [-1.0]))

    def test_labels(self):
        row = rm.to_record("q", "no_early_exit", 1, fake_result(answer=None, action="cap"), "r", "v", "cpu", {})
        self.assertEqual(row["final_answer"], "")
        self.assertEqual(row["actions"], ["CONTINUE x120", "CAP", "FORCED_EXIT"])
        row = rm.to_record("q", "no_early_exit", 1, fake_result(action="natural_end", forced_exit=False), "r", "v", "cpu", {})
        self.assertEqual(row["actions"], ["CONTINUE x120", "NATURAL_END"])

    def test_controller_seconds_is_not_clamped(self):
        row = rm.to_record("q", "voc_balanced", 1, fake_result(seconds=1.0, controller_seconds=1.5), "r", "v", "c", {})
        self.assertEqual(row["controller_seconds"], 1.5)   # the scorer rejects this row instead of hiding it


class GuardTest(unittest.TestCase):
    def test_check_reserved(self):
        rm.check_reserved(["math500:test/free.json"], holdout=False)
        rm.check_reserved(HOLDOUT[:2], holdout=True)
        with self.assertRaisesRegex(SystemExit, "holdout"):
            rm.check_reserved(["math500:test/free.json", HOLDOUT[0]], holdout=False)
        for flag in (False, True):
            with self.assertRaisesRegex(SystemExit, "archived"):
                rm.check_reserved([ARCHIVED[0]], holdout=flag)

    def test_smoke_ids_are_not_reserved(self):
        rm.check_reserved((ROOT / "inference/smoke3_ids.txt").read_text().split(), holdout=False)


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

    def test_load_existing(self):
        path = self.dir / "runs.jsonl"
        self.assertEqual(rm.load_existing(path), [])
        path.write_text('{"method": "m"}\n\n')
        self.assertEqual(rm.load_existing(path), [{"method": "m"}])

    def test_load_existing_drops_incomplete_last_line(self):
        path = self.dir / "runs.jsonl"
        path.write_text('{"method": "m"}\n{"method": "m", "prob')
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(rm.load_existing(path), [{"method": "m"}])
        self.assertIn("incomplete", err.getvalue())
        self.assertEqual(path.read_text(), '{"method": "m"}\n')
        path.write_text('{"method": "m"')                      # only a partial line
        with redirect_stderr(io.StringIO()):
            self.assertEqual(rm.load_existing(path), [])
        self.assertEqual(path.read_text(), "")

    def test_check_compatible(self):
        row = {"method": "m", "problem_id": "a", "seed": 1, "model_revision": "r", "policy_version": "v", "device": "d"}
        rm.check_compatible([row], "r", {"m": "v"}, "d")
        rm.check_compatible([dict(row, method="other")], "r", {"m": "v"}, "d")   # methods not in this run are kept
        for bad in ((["r2", {"m": "v"}, "d"]), (["r", {"m": "v2"}, "d"]), (["r", {"m": "v"}, "cpu/float32"])):
            with self.assertRaisesRegex(SystemExit, "Use a new --out"):
                rm.check_compatible([row], *bad)
        with self.assertRaisesRegex(SystemExit, "Use a new --out"):
            rm.check_compatible([dict(row, method="other", device="x")], "r", {"m": "v"}, "d")

    def test_lock(self):
        out = self.dir / "sub" / "runs.jsonl"
        first = rm.lock(out)
        with self.assertRaisesRegex(SystemExit, "Another runner"):
            rm.lock(out)
        first.close()
        rm.lock(out).close()


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.questions = self.dir / "q.jsonl"
        self.questions.write_text('{"problem_id": "a", "problem": "1"}\n{"problem_id": "b", "problem": "2"}\n')
        self.out = self.dir / "sub" / "runs.jsonl"
        FakeController.instances = []
        FakeController.think = None

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *extra, use_runpy=False, code="c0ffee"):
        argv = ["run_math500.py", "--questions", str(self.questions), "--out", str(self.out)] + list(extra)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.dict(sys.modules, {"voc_controller": fake_module()}))
            stack.enter_context(mock.patch.object(sys, "argv", argv))
            stack.enter_context(mock.patch.object(rm, "code_version", return_value=code))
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
        self.assertEqual(ctl.calls[0], ("1", 0, 4, True, "balanced"))        # warm-up, not written
        self.assertIn(("1", 7, 512, True, "token_first"), ctl.calls)
        self.assertIn(("1", 7, 128, False, None), ctl.calls)
        self.assertEqual(rows[0]["device"], "cpu/float32")
        self.assertEqual(rows[0]["model_revision"], "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca")
        self.assertIn("dtype:float32|code:c0ffee", rows[0]["policy_version"])
        self.assertIn("8 runs to do", log)
        self.assertIn("answer=\\boxed{1}", log)
        self.assertNotIn("WARNING", log)
        log = self.run_main("--methods", "voc_token_first", "fixed_cap_128", "--seeds", "7", "11",
                            "--device", "cpu", "--dtype", "float32")
        self.assertIn("0 runs to do (8 already", log)
        self.assertEqual(len(FakeController.instances), 1)    # nothing to do: the model is never loaded
        self.assertEqual(len(self.rows()), 8)

    def test_confidence_method_uses_confidence_stop_without_controller(self):
        self.run_main("--methods", "confidence_w16_p90", "no_early_exit", "--seeds", "1", "--limit", "1")
        calls = FakeController.instances[0].calls[1:]                       # skip the warm-up
        self.assertEqual(calls, [("1", 1, 512, False, None, "confidence"), ("1", 1, 512, False, None)])
        self.assertEqual([r["method"] for r in self.rows()], ["confidence_w16_p90", "no_early_exit"])
        self.assertTrue(self.rows()[0]["policy_version"].startswith("confidence_w16_p90-cap512|"))

    def test_resume_refuses_other_code_or_dtype(self):
        self.run_main("--methods", "no_early_exit", "--seeds", "1", "--limit", "1")
        with self.assertRaisesRegex(SystemExit, "Use a new --out"):
            self.run_main("--methods", "no_early_exit", "--seeds", "1", code="beef")
        with self.assertRaisesRegex(SystemExit, "Use a new --out"):
            self.run_main("--methods", "no_early_exit", "--seeds", "1", "--dtype", "float32")
        self.assertEqual(len(self.rows()), 1)

    def test_limit_and_revision(self):
        self.run_main("--methods", "no_early_exit", "--seeds", "1", "--limit", "1", "--revision", "r9")
        self.assertEqual([r["problem_id"] for r in self.rows()], ["a"])
        self.assertEqual(self.rows()[0]["model_revision"], "Qwen/Qwen3-0.6B@r9")
        self.assertEqual(FakeController.instances[0].args["revision"], "r9")

    def test_unpaired_thinking_is_reported(self):
        FakeController.think = lambda k: "sha-%d" % k
        log = self.run_main("--methods", "voc_balanced", "no_early_exit", "--seeds", "1", "--limit", "1")
        self.assertIn("different thinking sample", log)
        self.assertIn("1 runs had unpaired thinking samples", log)

    def test_holdout_flag(self):
        self.questions.write_text(json.dumps({"problem_id": HOLDOUT[0], "problem": "7"}) + "\n")
        with self.assertRaisesRegex(SystemExit, "holdout"):
            self.run_main("--methods", "voc_balanced", "--seeds", "1")
        self.assertFalse(self.out.exists())
        log = self.run_main("--methods", "voc_balanced", "--seeds", "1", "--holdout")
        self.assertIn("answer=(hidden)", log)
        self.assertNotIn("boxed", log)
        self.assertEqual(self.rows()[0]["final_answer"], "\\boxed{7}")

    def test_unknown_method_fails_before_loading(self):
        with self.assertRaises(ValueError):
            self.run_main("--methods", "voc_balanced", "nonsense")
        self.assertEqual(FakeController.instances, [])

    def test_module_entry_point(self):
        self.run_main("--methods", "voc_balanced", "--seeds", "3", use_runpy=True)
        self.assertEqual(len(self.rows()), 2)


if __name__ == "__main__":
    unittest.main()
