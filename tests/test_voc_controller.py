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

NUDGE_LEN = 30 if torch is None else len(vc.NUDGE)


def patched(stack, model, tok=None):
    """Make from_pretrained return the fakes (patched on the transformers classes, so runpy sees them too)."""
    tok = tok or fakes.FakeTokenizer()
    t = stack.enter_context(mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=tok))
    m = stack.enter_context(mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained", return_value=model))
    return t, m


def prefix_len(question="q?"):
    # fake chat template keeps the last 3 characters of the prompt, which ends in "\n" + question
    return len(tid("U:") + tid(("\n" + question)[-3:]) + tid("<think>\n"))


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
        self.assertIs(vc.pick_dtype("auto", "cpu"), torch.float16)
        self.assertIs(vc.pick_dtype("auto"), torch.float16)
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

    def make(self, model, stop_bias=-1.0, tok=None, with_layers=True, stop_after=None, **kw):
        fakes.write_weights(self.w, stop_bias, with_layers, stop_after)
        self.from_pretrained = patched(self.stack, model, tok)
        return vc.Controller("fake-model", self.w, device=kw.pop("device", "cpu"), **kw)

    def test_init_and_modes(self):
        c = self.make(fakes.FakeModel(), with_layers=False, mode="token_first", revision="rev1", dtype="bfloat16")
        self.assertEqual(c.layers, fakes.LAYERS)
        self.assertEqual(c.eos, {EOS, IM_END})
        self.assertEqual(c.think_end, THINK_END)
        self.assertEqual(c.V[0].shape, (fakes.HIDDEN, fakes.PCA_DIM))
        self.assertIs(c.dtype, torch.bfloat16)
        self.assertEqual(set(c.env), {"torch", "transformers"})
        self.assertEqual(c.mode, "token_first")
        c.set_mode("balanced")
        self.assertEqual(c.mode, "balanced")
        tok_call, model_call = self.from_pretrained
        tok_call.assert_called_once_with("fake-model", revision="rev1")
        model_call.assert_called_once_with("fake-model", revision="rev1", dtype=torch.bfloat16)

    def test_no_im_end_token(self):
        c = self.make(fakes.FakeModel(), tok=fakes.FakeTokenizer(im_end=False))
        self.assertEqual(c.eos, {EOS})

    def test_prompt_ids_handles_every_template_shape(self):
        for shape in ("dict", "nested", "list"):
            c = self.make(fakes.FakeModel(), tok=fakes.FakeTokenizer(template=shape))
            ids = c._prompt_ids("abc")
            self.assertEqual(ids, tid("U:") + tid("abc"), shape)
            self.assertTrue(all(isinstance(i, int) for i in ids))

    def test_sync_per_device(self):
        c = self.make(fakes.FakeModel())
        with mock.patch.object(torch.cuda, "synchronize") as cuda_sync, \
                mock.patch.object(torch.mps, "synchronize") as mps_sync:
            c._sync()                                           # cpu: nothing to wait for
            c.device = "cuda:0"; c._sync()
            c.device = "mps"; c._sync()
        cuda_sync.assert_called_once_with()
        mps_sync.assert_called_once_with()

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

    def test_exit_answer_feeds_only_pending_and_nudge_on_the_cache(self):
        model = fakes.FakeModel(queue=[EOS] + tid("42}"))
        c = self.make(model)
        o = model(input_ids=torch.tensor([[5, 6, 7]]))          # cache holds 3 tokens
        self.assertEqual(c._exit_answer(o.past_key_values, [8]), ("42", 3))
        self.assertEqual(model.calls[1]["tokens"], [8] + tid(vc.NUDGE))
        self.assertEqual(o.past_key_values.length, 3 + 1 + NUDGE_LEN + 2)   # 2 of the 3 answer tokens were fed back
        self.assertEqual(len(model.caches), 1)

    def test_exit_answer_eos_and_budget(self):
        model = fakes.FakeModel()
        c = self.make(model)
        model.queue = tid("4") + [EOS]
        self.assertEqual(c._exit_answer(fakes.FakeCache(), []), (None, 1))
        model.queue = tid("123456")                             # exit_max_tokens = 5, never closes the brace
        self.assertEqual(c._exit_answer(fakes.FakeCache(), []), (None, 5))

    def test_solve_stop_immediately(self):
        model = fakes.FakeModel(think=tid("hm") + [THINK_END], queue=[EOS] + tid("7}"))
        c = self.make(model, stop_bias=5.0)
        r = c.solve("q?", seed=11)
        ctx = prefix_len() + 3 + len(tid("\n\n"))
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["forced_exit"]), ("7", "stop", 0, True))
        self.assertEqual((r["think_tokens"], r["answer_tokens"], r["exit_tokens"]), (3, 0, 2))
        self.assertEqual((r["generated_tokens"], r["tokens"]), (5, 5))
        self.assertEqual(r["input_tokens"], prefix_len() + ctx + NUDGE_LEN)
        self.assertEqual(len(r["p_stop"]), 1)
        self.assertGreater(r["policy_score"][0], 0)
        self.assertGreater(r["controller_seconds"], 0)
        self.assertLessEqual(r["controller_seconds"], r["seconds"])
        self.assertTrue(model.calls[0]["hidden"])
        self.assertEqual(len(model.caches), 1)                  # one prefill, the exit reuses its cache
        g = model.generate_calls[0]
        self.assertEqual(g["seed"], 11)
        self.assertEqual(g["prompt"], model.calls[0]["tokens"][:prefix_len()])
        self.assertIn(THINK_END, g["eos_token_id"])
        self.assertEqual((g["do_sample"], g["temperature"], g["top_p"], g["top_k"], g["max_new_tokens"]),
                         (True, 0.6, 0.95, 20, 4))

    def test_solve_stop_mid_answer(self):
        model = fakes.FakeModel(think=tid("t"), queue=tid("abcd") + tid("9}"))
        c = self.make(model, stop_after=2)                      # STOP at answer token t = 3
        r = c.solve("q?")
        ctx = prefix_len() + 1 + len(tid("\n</think>\n\n"))
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["answer_tokens"]), ("9", "stop", 3, 3))
        self.assertEqual(r["text"], "abc")
        self.assertEqual(len(r["policy_score"]), 4)
        self.assertEqual([s > 0 for s in r["policy_score"]], [False, False, False, True])
        self.assertEqual(r["generated_tokens"], 1 + 3 + 2)
        self.assertEqual(r["input_tokens"], prefix_len() + ctx + NUDGE_LEN)
        self.assertEqual(model.caches[0].length, ctx + 3 + NUDGE_LEN + 1)   # ctx, a b c, nudge, "9"

    def test_solve_natural_end_with_box(self):
        text = "so \\boxed{9}"
        model = fakes.FakeModel(think=tid("x"), queue=tid(text) + [IM_END])
        c = self.make(model)
        r = c.solve("q?")
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["forced_exit"]), ("9", "natural_end", len(text), False))
        self.assertEqual((r["exit_tokens"], r["text"]), (0, text))
        self.assertEqual(r["input_tokens"], prefix_len() + prefix_len() + 1 + len(tid("\n</think>\n\n")))
        self.assertEqual(len(r["p_stop"]), len(text) + 1)

    def test_confidence_uses_only_trailing_emitted_tokens_and_pays_exit_cost(self):
        class MixedConfidenceModel(fakes.FakeModel):
            def __call__(self, *args, **kwargs):
                output = super().__call__(*args, **kwargs)
                # First emitted token ~uniform, later tokens virtually certain.
                output.logits *= 0.01 if len(self.calls) == 1 else 4
                return output

        model = MixedConfidenceModel(think=tid("t"), queue=tid("abcdefghijklmnopqX9}"))
        ctl = self.make(model, stop_bias=5.0)
        row = ctl.solve("q?", controller=False, confidence_stop=True)
        self.assertEqual((row["action"], row["stop_at"], row["answer"]), ("stop", 17, "9"))
        self.assertEqual(row["generated_tokens"], 1 + 17 + 2)
        self.assertEqual(row["input_tokens"], 2 * prefix_len() + 1 + len(tid("\n</think>\n\n")) + NUDGE_LEN)
        self.assertEqual(row["p_stop"], [])
        self.assertGreater(row["controller_seconds"], 0)
        self.assertFalse(any(call["hidden"] for call in model.calls))

    def test_confidence_allows_low_confidence_text_to_finish_naturally(self):
        text = "ordinary words \\boxed{9}"
        ctl = self.make(fakes.FakeModel(queue=tid(text) + [EOS]), stop_bias=5.0)
        row = ctl.solve("q?", controller=False, confidence_stop=True)
        self.assertEqual((row["action"], row["answer"], row["exit_tokens"]), ("natural_end", "9", 0))
        with self.assertRaisesRegex(ValueError, "one early stopping rule"):
            ctl.solve("q?", confidence_stop=True)

    def test_solve_natural_end_without_box_uses_exit(self):
        model = fakes.FakeModel(think=[], queue=tid("ab") + [EOS] + tid("3}"))
        c = self.make(model)
        r = c.solve("q?", controller=False)
        self.assertEqual((r["answer"], r["action"], r["exit_tokens"], r["forced_exit"]), ("3", "natural_end", 2, True))
        self.assertEqual((r["controller_seconds"], r["p_stop"], r["policy_score"]), (0.0, [], []))
        self.assertFalse(any(call["hidden"] for call in model.calls))
        self.assertEqual(model.calls[3]["tokens"], tid(vc.NUDGE))   # EOS is not fed back before the nudge

    def test_solve_cap_has_no_unused_forward(self):
        model = fakes.FakeModel(think=tid("t"), queue=tid("abc") + tid("5}"))
        c = self.make(model)
        r = c.solve("q?", cap=3, controller=False)
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["answer_tokens"]), ("5", "cap", 3, 3))
        self.assertEqual(model.calls[3]["tokens"], tid("c") + tid(vc.NUDGE))  # last answer token fed with the nudge
        self.assertEqual(len(model.calls), 1 + 2 + 1 + 1)        # prefill, a, b, c+nudge, "5"

    def test_cap_zero_exits_immediately(self):
        model = fakes.FakeModel(think=tid("t"), queue=[EOS] + tid("2}"))
        c = self.make(model, stop_bias=5.0)
        r = c.solve("q?", cap=0)                                 # loop never runs, controller never consulted
        self.assertEqual((r["answer"], r["action"], r["stop_at"], r["p_stop"]), ("2", "cap", 0, []))

    def test_cap_with_box_skips_exit(self):
        model = fakes.FakeModel(think=tid("t"), queue=tid("\\boxed{1}"))
        c = self.make(model)
        r = c.solve("q?", cap=len("\\boxed{1}"), controller=False)
        self.assertEqual((r["answer"], r["action"], r["forced_exit"], r["exit_tokens"]), ("1", "cap", False, 0))

    def test_same_thinking_gives_same_think_sha(self):
        c = self.make(fakes.FakeModel(think=tid("ab"), queue=[EOS, EOS, EOS, EOS]))
        a, b = c.solve("q?", controller=False), c.solve("q?", controller=False)
        self.assertEqual(a["think_sha"], b["think_sha"])
        c.model.think = tid("ac")
        self.assertNotEqual(c.solve("q?", controller=False)["think_sha"], a["think_sha"])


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
        printed = self.run_main(["--jsonl", str(qs), "--no-controller", "--cap", "1"], tid("x6}"))
        self.assertEqual(json.loads(printed.splitlines()[0])["action"], "cap")

    def test_module_entry_point(self):
        out = json.loads(self.run_main(["--question", "q?"], tid("X4}"), use_runpy=True))
        self.assertEqual(out["answer"], "4")


if __name__ == "__main__":
    unittest.main()
