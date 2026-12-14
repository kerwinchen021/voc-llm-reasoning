"""VoC v68 controller: run Qwen3-0.6B with token-level STOP/CONTINUE decisions (online inference).

Pipeline (same as the paper's v60 + v68 setting):
  1. prompt  = chat template (enable_thinking=True) of PROMPT.format(question) + "<think>\n"
  2. think   = up to 64 sampled tokens (temperature 0.6, top-p 0.95, top-k 20), stop at </think>
  3. suffix  = "\n\n" if the thinking ended by itself, else "\n</think>\n\n"
  4. answer  = greedy CoT, one token at a time (cap 512). Before writing answer token t the controller reads the
               free state x_t (PCA of layers 14 and 21 + rolling log-prob/entropy + position + think length),
               and exits iff  theta . [z_t, rollmean16(p_stop), 1] > 0.
  5. exit    = append "\n\nFinal numerical answer: \boxed{" and greedily write <= 16 tokens up to the matching brace.
     If the model ends its answer by itself, the last \boxed{...} in the text is the answer (the nudge is used if none).

Weights: model/voc_v68_controller.npz (+ .json) from export_policy.py, and model/pca.pt from answer_job.py.
Modes: accuracy_first (lambda 0.05), balanced (0.2), token_first (0.4).

NOTE: the paper's numbers are computed offline on banked v60 trajectories (v68_policy.py, cross-fitted). This online
runner reproduces that setting but omits v60's archived late multiple-choice step and repair cascade, so its
accuracy can differ slightly. Smoke-test it on a GPU before relying on it.

Integration changes (integrate-v68-math500 branch; decision rule and features are unchanged):
  * solve(..., controller=False) runs the same pipeline with the controller switched off. With cap=512 this is the
    "no early exit" baseline; with a smaller cap it is the "fixed cap N" baseline (forced exit at token N).
  * solve() also returns cost fields used by evaluation/zhuowei/score_runs.py: generated_tokens, input_tokens
    (every sequence fed to a fresh forward pass), controller_seconds, plus the answer text for auditing.
  * --device auto picks cuda > mps > cpu; --dtype auto uses float16 (the training setting) on every device;
    --revision pins the Hugging Face model revision.
  * apply_chat_template output is normalised (transformers 5.x returns a dict, which list() turned into key names).
  * The exit answer reuses the KV cache (only the nudge is fed) instead of re-feeding the whole sequence; the answer
    loop no longer runs an unused forward pass after the cap-th token.
  * On cuda/mps the device is synchronised before the controller timer starts, so controller_seconds excludes the
    model's pending forward pass.
  * solve() also returns think_sha (to audit that methods share the same thinking sample), forced_exit (the nudge was
    used), and for controller runs a per-token trace of p_stop and the policy score.

Usage:
  python voc_controller.py --model Qwen/Qwen3-0.6B --weights ../model --mode balanced --question "What is 17*23?"
  python voc_controller.py --model /path/qwen3-0.6b --weights ../model --jsonl questions.jsonl --out preds.jsonl
    (questions.jsonl: one {"id": ..., "question": ...} per line)
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from voc_policy import WeightsError, load_weights  # torch-free checks of the exported weights

PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
NUDGE = "\n\nFinal numerical answer: \\boxed{"


def brace_cut(s):
    depth = 1
    for j, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return j
    return None


def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j = brace_cut(text[i + 7:])
    return text[i + 7:i + 7 + j].strip() if j is not None else None


MODES = ("accuracy_first", "balanced", "token_first")
CONFIDENCE_WINDOW = 16
CONFIDENCE_LOG_THRESHOLD = math.log(0.90)


DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def pick_dtype(dtype, device=None):
    """auto = float16, the training setting (also on CPU: same policy scores as float32 and ~2x faster there)."""
    if dtype == "auto":
        return torch.float16
    return DTYPES[dtype] if isinstance(dtype, str) else dtype


def pick_device(device="auto"):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Controller:
    def __init__(self, model_dir, weights_dir, mode="balanced", device="auto", revision=None, dtype="auto"):
        w = Path(weights_dir)
        load_weights(w).theta(mode)  # clear WeightsError for missing files, wrong shapes or an unknown mode
        if not (w / "pca.pt").is_file():
            raise WeightsError(f"missing {w / 'pca.pt'} (copy RES_DIR/pca.pt from collect_exits.py into the weights folder)")
        self.meta = json.loads((w / "voc_v68_controller.json").read_text())
        z = np.load(w / "voc_v68_controller.npz")
        self.mean, self.scale = z["scaler_mean"], z["scaler_scale"]
        self.coef, self.icpt = z["stop_coef"], float(z["stop_intercept"][0])
        self.thetas = {m: z[f"pg_theta_{m}"] for m in MODES}
        self.set_mode(mode)
        pca = torch.load(w / "pca.pt", map_location="cpu")
        self.mu = [m.float().numpy() for m in pca["mu"]]
        self.V = [v.float().numpy()[:, :self.meta["pca_dim"]] for v in pca["V"]]
        self.layers = tuple(pca.get("layers", self.meta["layers"]))
        self.revision = revision
        self.tok = AutoTokenizer.from_pretrained(model_dir, revision=revision)
        self.device = pick_device(device)
        self.dtype = pick_dtype(dtype, self.device)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, revision=revision, dtype=self.dtype).to(self.device).eval()
        n_layers = getattr(getattr(self.model, "config", None), "num_hidden_layers", None)
        if n_layers is not None and max(self.layers) > n_layers:
            raise WeightsError(f"the weights read layers {self.layers} but {model_dir} has only {n_layers} layers; "
                               "re-run collect_exits.py and export_policy.py for this model")
        self.eos = {self.tok.eos_token_id}
        if "<|im_end|>" in self.tok.get_vocab():
            self.eos.add(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.enc = lambda s: self.tok.encode(s, add_special_tokens=False)
        self.env = dict(torch=torch.__version__, transformers=transformers.__version__)

    def _sync(self):
        """Wait for queued GPU work, so timers measure what they claim to measure."""
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        elif str(self.device).startswith("mps"):
            torch.mps.synchronize()

    def set_mode(self, mode):
        self.mode, self.theta = mode, self.thetas[mode]

    def _prompt_ids(self, question):
        # transformers 5.x returns a dict (BatchEncoding) from apply_chat_template(tokenize=True); 4.x returns a list.
        out = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=question)}],
                                           tokenize=True, add_generation_prompt=True, enable_thinking=True)
        ids = out["input_ids"] if hasattr(out, "keys") else out
        if len(ids) and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return [int(i) for i in ids]

    # ---- free state -----------------------------------------------------------------
    def _features(self, hs, lp_prev, ent_prev, t, think_len):
        parts = []
        for li, l in enumerate(self.layers):
            h = hs[l][0, -1].float().cpu().numpy()
            parts.append(((h - self.mu[li]) @ self.V[li]).astype(np.float16).astype(np.float32))
        def roll(x, w):
            seg = x[max(0, len(x) - w):]
            return float(np.mean(seg))
        lp, en = np.array(lp_prev), np.array(ent_prev)
        tail = [t / 512, roll(lp, 16), roll(en, 16), roll(lp, 64), roll(en, 64), think_len / 64]
        return np.concatenate(parts + [np.array(tail, np.float32)])

    def _exit_answer(self, past, pending):
        """Force an answer: feed `pending` (tokens not yet in the KV cache) + NUDGE on top of the cache `past`, then
        greedily write <= exit_max_tokens tokens up to the matching brace. Returns (answer or None, tokens written)."""
        ids = torch.tensor([pending + self.enc(NUDGE)], device=self.device)
        out, text, n = [], "", 0
        with torch.inference_mode():
            o = self.model(input_ids=ids, past_key_values=past, use_cache=True)
            for _ in range(self.meta["exit_max_tokens"]):
                x = int(o.logits[0, -1].argmax())
                if x in self.eos:
                    break
                out.append(x); n += 1
                text = self.tok.decode(out, skip_special_tokens=True)
                if brace_cut(text) is not None:
                    break
                o = self.model(input_ids=torch.tensor([[x]], device=self.device), past_key_values=o.past_key_values, use_cache=True)
        j = brace_cut(text)
        return (text[:j].strip() if j is not None else None), n

    # ---- one question ---------------------------------------------------------------
    def solve(self, question, seed=103303, cap=512, controller=True, *, confidence_stop=False):
        """Answer one question. controller=False disables early exit (baseline: greedy CoT up to `cap` tokens).

        confidence_stop=True with controller=False compares the last 16 emitted greedy answer tokens'
        geometric mean probability against 0.90 at each position with a full window.
        generated_tokens = think + answer + exit tokens (same as `tokens`). input_tokens = tokens fed that the model
        did not generate in this solve: the prompt (thinking stage), the prompt + thinking + suffix re-fed once for the
        answer stage, and the nudge when a forced exit is used. controller_seconds = features + policy time.
        """
        if controller and confidence_stop:
            raise ValueError("Choose one early stopping rule")
        t0 = time.perf_counter()
        prefix = self._prompt_ids(question) + self.enc("<think>\n")
        torch.manual_seed(seed)
        with torch.inference_mode():
            g = self.model.generate(input_ids=torch.tensor([prefix], device=self.device), max_new_tokens=self.meta["think_tokens"],
                                    do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                    eos_token_id=list(self.eos) + [self.think_end], pad_token_id=self.tok.eos_token_id)
        think = g[0, len(prefix):].tolist()
        ended = bool(think) and think[-1] == self.think_end
        ctx = prefix + think + self.enc("\n\n" if ended else "\n</think>\n\n")
        ans, lp_prev, ent_prev, p_hist, scores = [], [0.0], [0.0], [], []
        ctrl_s = 0.0
        hidden = bool(controller)

        def finish(answer, action, stop_at, n_exit, forced):
            gen = len(think) + len(ans) + n_exit
            self._sync()
            return dict(answer=answer, action=action, stop_at=stop_at, tokens=gen, seconds=time.perf_counter() - t0,
                        generated_tokens=gen, input_tokens=len(prefix) + len(ctx) + (len(self.enc(NUDGE)) if forced else 0),
                        think_tokens=len(think), answer_tokens=len(ans), exit_tokens=n_exit, forced_exit=forced,
                        controller_seconds=ctrl_s, think_sha=hashlib.sha256(json.dumps(think).encode()).hexdigest()[:16],
                        p_stop=[round(p, 4) for p in p_hist], policy_score=[round(v, 4) for v in scores],
                        text=self.tok.decode(ans, skip_special_tokens=True))

        with torch.inference_mode():
            o = self.model(input_ids=torch.tensor([ctx], device=self.device), use_cache=True, output_hidden_states=hidden)
            pending = []                                             # answer tokens not yet fed to the model
            for t in range(cap):
                if confidence_stop and t >= CONFIDENCE_WINDOW:
                    # lp_prev[0] is a sentinel. With t >= W the slice contains only emitted answer tokens.
                    self._sync()
                    c0 = time.perf_counter()
                    mean_logp = sum(lp_prev[-CONFIDENCE_WINDOW:]) / CONFIDENCE_WINDOW
                    stop = mean_logp >= CONFIDENCE_LOG_THRESHOLD
                    ctrl_s += time.perf_counter() - c0
                    if stop:
                        a, n_exit = self._exit_answer(o.past_key_values, [])
                        return finish(a, "stop", t, n_exit, True)
                if controller:
                    self._sync()
                    c0 = time.perf_counter()
                    x = self._features(o.hidden_states, lp_prev, ent_prev, t, len(think))
                    z = (x - self.mean) / self.scale
                    p_hist.append(1 / (1 + math.exp(-(float(z @ self.coef) + self.icpt))))
                    proll = float(np.mean(p_hist[-16:]))
                    scores.append(float(np.r_[z, proll, 1.0] @ self.theta))
                    ctrl_s += time.perf_counter() - c0
                    if scores[-1] > 0:                               # STOP
                        a, n_exit = self._exit_answer(o.past_key_values, [])
                        return finish(a, "stop", t, n_exit, True)
                logits = o.logits[0, -1].float(); logp = logits.log_softmax(-1)
                y = int(logits.argmax())                             # CONTINUE (greedy, as in v60)
                if y in self.eos:
                    break
                ans.append(y)
                lp_prev.append(float(logp[y])); ent_prev.append(float(-(logp.exp() * logp).sum()))
                if len(ans) == cap:                                  # no forward pass whose output is never used
                    pending = [y]
                    break
                o = self.model(input_ids=torch.tensor([[y]], device=self.device), past_key_values=o.past_key_values,
                               use_cache=True, output_hidden_states=hidden)
        action = "cap" if len(ans) >= cap else "natural_end"
        a = last_boxed(self.tok.decode(ans, skip_special_tokens=True))
        if a is not None:
            return finish(a, action, len(ans), 0, False)
        a, n_exit = self._exit_answer(o.past_key_values, pending)
        return finish(a, action, len(ans), n_exit, True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run Qwen3 with the v68 stop controller on one question or a JSONL file.")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B"); ap.add_argument("--weights", default=str(Path(__file__).resolve().parent.parent / "model"))
    ap.add_argument("--mode", default="balanced", choices=list(MODES))
    ap.add_argument("--device", default="auto", help="auto (cuda > mps > cpu), cuda, mps or cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto"] + list(DTYPES), help="auto = float16 (training setting)")
    ap.add_argument("--revision", default=None, help="Hugging Face model revision (default: the one in the weights json)")
    ap.add_argument("--cap", type=int, default=512, help="maximum answer (CoT) tokens")
    ap.add_argument("--no-controller", action="store_true", help="disable early exit (baseline)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--question"); src.add_argument("--jsonl")
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=103303)
    a = ap.parse_args(argv)
    if a.cap < 1:
        ap.error("--cap must be at least 1")
    if a.jsonl and not Path(a.jsonl).is_file():
        ap.error(f"--jsonl file not found: {a.jsonl}")
    try:
        weights = load_weights(a.weights)
        rev = a.revision or weights.meta.get("revision")
        c = Controller(a.model, a.weights, a.mode, a.device, revision=rev, dtype=a.dtype)
    except WeightsError as e:
        ap.error(str(e))
    run = lambda q: c.solve(q, a.seed, cap=a.cap, controller=not a.no_controller)
    if a.question:
        print(json.dumps(run(a.question), ensure_ascii=False, indent=1)); return 0
    failed = 0
    out = open(a.out, "w") if a.out else None
    with open(a.jsonl) as questions:
        for n, line in enumerate(questions, 1):
            if not line.strip():
                continue
            try:  # a bad line is reported and skipped; the rest of the batch still runs
                q = json.loads(line)
                r = dict(id=q.get("id"), **run(q["question"]))
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
                failed += 1
                r = dict(id=None, line=n, error=f"{type(e).__name__}: {e}")
                print(f"voc_controller.py: line {n}: {r['error']}", file=sys.stderr)
            s = json.dumps(r, ensure_ascii=False); print(s, flush=True)
            if out: out.write(s + "\n")
    if out: out.close()
    return 1 if failed else 0


if __name__ == "__main__":
    rc = main()
    if rc:  # non-zero only when some --jsonl lines failed
        sys.exit(rc)
