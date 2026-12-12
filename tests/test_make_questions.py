"""Unit tests for inference/make_questions.py with a fake MATH-500 table (no download)."""

import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "inference" / "make_questions.py"
sys.path.insert(0, str(ROOT / "inference"))
import make_questions as mq  # noqa: E402
import select_math500  # noqa: E402  (on sys.path via make_questions)

HOLDOUT = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().split()
ARCHIVED = (ROOT / "evaluation/zhuowei/archive/initial50/selected_ids.txt").read_text().split()


def fake_rows():
    """Two reserved questions first (holdout, archived), then three free ones."""
    ids = [HOLDOUT[0], ARCHIVED[0], "math500:test/free/1.json", "math500:test/free/2.json", "math500:test/free/3.json"]
    return [{"unique_id": i[len("math500:"):], "problem": "P%d" % k, "subject": "S", "level": k % 5 + 1,
             "answer": "A%d" % k} for k, i in enumerate(ids)]


class MakeQuestionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.out = self.dir / "sub" / "q.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, *args, use_runpy=False):
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(select_math500, "load_rows", return_value=fake_rows()))
            stack.enter_context(mock.patch.object(mq, "load_rows", return_value=fake_rows()))
            stack.enter_context(mock.patch.object(sys, "argv", ["make_questions.py", "--out", str(self.out)] + list(args)))
            stack.enter_context(redirect_stderr(io.StringIO()))
            buf = stack.enter_context(redirect_stdout(io.StringIO()))
            if use_runpy:
                runpy.run_path(str(SCRIPT), run_name="__main__")
            else:
                mq.main()
        return json.loads(buf.getvalue())

    def written(self):
        return [json.loads(line) for line in self.out.read_text().splitlines()]

    def test_reserved_ids_cover_holdout_and_archive(self):
        reserved = mq.reserved_ids()
        self.assertEqual(len(reserved), 150)
        self.assertTrue(set(HOLDOUT) <= reserved)

    def test_pick_skips_reserved_and_writes_ids(self):
        ids_out = self.dir / "ids.txt"
        report = self.run_main("--pick", "2", "--ids-out", str(ids_out))
        self.assertEqual(report["questions"], 2)
        rows = self.written()
        self.assertEqual([r["problem_id"] for r in rows], ["math500:test/free/1.json", "math500:test/free/2.json"])
        self.assertEqual(set(rows[0]), {"problem_id", "problem", "subject", "level"})   # no answers
        self.assertEqual(ids_out.read_text().split(), [r["problem_id"] for r in rows])

    def test_pick_without_ids_out(self):
        self.run_main("--pick", "1")
        self.assertEqual(len(self.written()), 1)

    def test_ids_file(self):
        ids = self.dir / "ids.txt"
        ids.write_text("math500:test/free/3.json\n")
        self.run_main("--ids", str(ids))
        self.assertEqual(self.written()[0]["problem"], "P4")

    def test_refuses_reserved_unless_allowed(self):
        ids = self.dir / "ids.txt"
        ids.write_text(HOLDOUT[0] + "\n")
        with self.assertRaises(SystemExit) as ctx:
            self.run_main("--ids", str(ids))
        self.assertIn("Refusing", str(ctx.exception))
        self.run_main("--ids", str(ids), "--allow-reserved")
        self.assertEqual(self.written()[0]["problem_id"], HOLDOUT[0])

    def test_unknown_id(self):
        ids = self.dir / "ids.txt"
        ids.write_text("math500:test/nope.json\n")
        with self.assertRaises(SystemExit) as ctx:
            self.run_main("--ids", str(ids))
        self.assertIn("Unknown", str(ctx.exception))

    def test_needs_exactly_one_source(self):
        for args in ((), ("--pick", "1", "--ids", "x"), ("--pick", "-3"), ("--pick", "0")):
            with self.assertRaises(SystemExit):
                self.run_main(*args)

    def test_module_entry_point(self):
        self.run_main("--pick", "3", use_runpy=True)
        self.assertEqual(len(self.written()), 3)


if __name__ == "__main__":
    unittest.main()
