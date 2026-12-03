"""Unit tests for controller/v68/scripts/voc_controller.py with a fake tokenizer and a scripted fake model."""

import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest import mock

try:
    import torch
    import transformers
except ImportError:  # pragma: no cover - the offline suite still runs without torch
    torch = None

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "controller" / "v68" / "scripts" / "voc_controller.py"
sys.path.insert(0, str(SCRIPT.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if torch is not None:
    import voc_controller as vc
    import fakes
    from fakes import EOS, IM_END, THINK_END, tid


def patched(stack, model, tok=None):
    """Make from_pretrained return the fakes (patched on the transformers classes, so runpy sees them too)."""
    tok = tok or fakes.FakeTokenizer()
    stack.enter_context(mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=tok))
    stack.enter_context(mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", return_value=model))
    return tok


@unittest.skipIf(torch is None, "torch and transformers are not installed")
class HelperTest(unittest.TestCase):
    def test_brace_cut(self):
        self.assertEqual(vc.brace_cut("42}"), 2)
        self.assertEqual(vc.brace_cut("\\frac{1}{2}} tail"), 11)
        self.assertIsNone(vc.brace_cut("{open"))

    def test_last_boxed(self):
        self.assertEqual(vc.last_boxed("a \\boxed{1} b \\boxed{ 2 }"), "2")
        self.assertIsNone(vc.last_boxed("no box"))
        self.assertIsNone(vc.last_boxed("\\boxed{unclosed"))

    def test_pick_dtype(self):
        self.assertIs(vc.pick_dtype("auto", "cpu"), torch.float32)
        self.assertIs(vc.pick_dtype("auto", "cuda"), torch.float16)
        self.assertIs(vc.pick_dtype("bfloat16", "cpu"), torch.bfloat16)
        self.assertIs(vc.pick_dtype(torch.float64, "cpu"), torch.float64)

    def test_pick_device(self):
        self.assertEqual(vc.pick_device("cpu"), "cpu")
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(vc.pick_device(), "cuda")
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with mock.patch.object(torch.backends.mps, "is_available", return_value=True):
                self.assertEqual(vc.pick_device(), "mps")
            with mock.patch.object(torch.backends.mps, "is_available", return_value=False):
                self.assertEqual(vc.pick_device(), "cpu")
            with mock.patch.object(torch.backends, "mps", None):
                self.assertEqual(vc.pick_device("auto"), "cpu")


@unittest.skipIf(torch is None, "torch and transformers are not installed")
class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.w = Path(self.tmp.name)
        self.stack = ExitStack()

    def tearDown(self):
        self.stack.close()
        self.tmp.cleanup()

    def make(self, model, stop_bias=-1.0, tok=None, with_layers=True, **kw):
        fakes.write_weights(self.w, stop_bias, with_layers)
        patched(self.stack, model, tok)
        return vc.Controller("fake-model", self.w, device="cpu", **kw)

    def test_init_and_modes(self):
        c = self.make(fakes.FakeModel(), with_layers=False, mode="token_first")
        self.assertEqual(c.layers, fakes.LAYERS)
        self.assertEqual(c.eos, {EOS, IM_END})
        self.assertEqual(c.think_end, THINK_END)
        self.assertEqual(c.V[0].shape, (fakes.HIDDEN, fakes.PCA_DIM))
        self.assertIs(c.dtype, torch.float32)
        self.assertEqual(c.mode, "token_first")
        c.set_mode("balanced")
        self.assertEqual(c.mode, "balanced")

    def test_no_im_end_token(self):
        c = self.make(fakes.FakeModel(), tok=fakes.FakeTokenizer(im_end=False))
        self.assertEqual(c.eos, {EOS})

    def test_prompt_ids_handles_every_template_shape(self):
        for shape in ("dict", "nested", "list"):
            c = self.make(fakes.FakeModel(), tok=fakes.FakeTokenizer(template=shape))
            ids = c._prompt_ids("abc")
            self.assertEqual(ids, tid("U:") + tid("abc"), shape)
            self.assertTrue(all(isinstance(i, int) for i in ids))

    def test_features(self):
        c = self.make(fakes.FakeModel())
        hs = tuple(torch.full((1, 3, fakes.HIDDEN), float(k)) for k in range(3))
        x = c._features(hs, [0.0, -1.0], [0.0, 2.0], 7, 32)
        self.assertEqual(x.shape, (fakes.N_FEATURES,))
        self.assertEqual(list(x[:2]), [4.0, 4.0])          # layer 1: (1 - 0) * 4 ones
        self.assertEqual(list(x[2:4]), [8.0, 8.0])         # layer 2
        self.assertAlmostEqual(x[4], 7 / 512)
        self.assertAlmostEqual(x[5], -0.5)
        self.assertAlmostEqual(x[9], 0.5)

    def test_exit_answer_variants(self):
        c = self.make(fakes.FakeModel(queue=tid("42}")))
        self.assertEqual(c._exit_answer([5, 6]), ("42", 3, 2 + len(vc.NUDGE)))
        c.model.queue = tid("4") + [EOS]
        self.assertEqual(c._exit_answer([5])[:2], (None, 1))
        c.model.queue = tid("123456")                          # meta exit_max_tokens = 5, never closes the brace
        self.assertEqual(c._exit_answer([5])[:2], (None, 5))

    def test_solve_stop(self):
        model = fakes.FakeModel(think=tid("hm") + [THINK_END], queue=[EOS] + tid("7}"))
        c = self.make(model, stop_bias=5.0)
        r = c.solve("q?", seed=1)
        prefix = len(tid("U:") + tid("\nq?") + tid("<think>\n"))  # fake template keeps the last 3 chars
        ctx = prefix + 3 + len(tid("\n\n"))
        self.assertEqual((r["answer"], r["action"], r["stop_at"]), ("7", "stop", 0))
        self.assertEqual((r["think_tokens"], r["answer_tokens"], r["exit_tokens"]), (3, 0, 2))
        self.assertEqual(r["generated_tokens"], 5)
        self.assertEqual(r["tokens"], 5)
        self.assertEqual(r["input_tokens"], prefix + ctx + ctx + len(vc.NUDGE))
        self.assertGreater(r["controller_seconds"], 0)
        self.assertLessEqual(r["controller_seconds"], r["seconds"])
        self.assertTrue(model.calls[0]["hidden"])

    def test_solve_natural_end_with_box(self):
        text = "so \\boxed{9}"
        model = fakes.FakeModel(think=tid("x"), queue=tid(text) + [IM_END])
        c = self.make(model)
        r = c.solve("q?")
        prefix = len(tid("U:") + tid("\nq?") + tid("<think>\n"))  # fake template keeps the last 3 chars
        self.assertEqual((r["answer"], r["action"], r["stop_at"]), ("9", "natural_end", len(text)))
        self.assertEqual((r["exit_tokens"], r["text"]), (0, text))
        self.assertEqual(r["input_tokens"], prefix + prefix + 1 + len(tid("\n</think>\n\n")))

    def test_solve_natural_end_without_box_uses_exit(self):
        model = fakes.FakeModel(think=[], queue=tid("ab") + [EOS] + tid("3}"))
        c = self.make(model)
        r = c.solve("q?", controller=False)
        self.assertEqual((r["answer"], r["action"], r["exit_tokens"]), ("3", "natural_end", 2))
        self.assertEqual(r["controller_seconds"], 0.0)
        self.assertFalse(any(call["hidden"] for call in model.calls))

    def test_solve_cap(self):
        model = fakes.FakeModel(think=tid("t"), queue=tid("abcX") + tid("5}"))  # X: logits after the cap, unused
        c = self.make(model)
        r = c.solve("q?", cap=3, controller=False)
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["answer_tokens"]), ("5", "cap", 3, 3))


@unittest.skipIf(torch is None, "torch and transformers are not installed")
class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        fakes.write_weights(self.dir, stop_bias=5.0)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, args, queue, use_runpy=False):
        with ExitStack() as stack:
            patched(stack, fakes.FakeModel(think=[THINK_END], queue=queue))
            stack.enter_context(mock.patch.object(sys, "argv", ["voc_controller.py", "--weights", str(self.dir),
                                                                "--device", "cpu"] + args))
            buf = io.StringIO()
            with redirect_stdout(buf):
                if use_runpy:
                    runpy.run_path(str(SCRIPT), run_name="__main__")
                else:
                    vc.main()
        return buf.getvalue()

    def test_single_question(self):
        out = json.loads(self.run_main(["--question", "q?"], tid("X8}")))  # X: answer-phase logits, unused on STOP
        self.assertEqual((out["answer"], out["action"]), ("8", "stop"))

    def test_jsonl_with_and_without_out(self):
        qs = self.dir / "q.jsonl"
        qs.write_text('{"id": "a", "question": "q1"}\n{"id": "b", "question": "q2"}\n')
        preds = self.dir / "p.jsonl"
        printed = self.run_main(["--jsonl", str(qs), "--out", str(preds), "--revision", "r1"], tid("X1}X2}"))
        rows = [json.loads(line) for line in preds.read_text().splitlines()]
        self.assertEqual([(r["id"], r["answer"]) for r in rows], [("a", "1"), ("b", "2")])
        self.assertEqual(len(printed.splitlines()), 2)
        printed = self.run_main(["--jsonl", str(qs), "--no-controller", "--cap", "1"], tid("xY6}"))
        self.assertEqual(json.loads(printed.splitlines()[0])["action"], "cap")

    def test_module_entry_point(self):
        out = json.loads(self.run_main(["--question", "q?"], tid("X4}"), use_runpy=True))
        self.assertEqual(out["answer"], "4")


if __name__ == "__main__":
    unittest.main()
