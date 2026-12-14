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

Usage:
  python voc_controller.py --model Qwen/Qwen3-0.6B --weights ../model --mode balanced --question "What is 17*23?"
  python voc_controller.py --model /path/qwen3-0.6b --weights ../model --jsonl questions.jsonl --out preds.jsonl
    (questions.jsonl: one {"id": ..., "question": ...} per line)
"""
import argparse, json, logging, sys, time
from pathlib import Path
import numpy as np

from voc_policy import MODES, StopRule, WeightsError, load_weights, tail_features

log = logging.getLogger("voc_controller")
try:  # torch / transformers are only needed for online inference; give a clear message if they are missing
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as e:  # pragma: no cover - exercised only without the GPU extras
    torch = None
    _IMPORT_ERROR = e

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


class Controller:
    def __init__(self, model_dir, weights_dir, mode="balanced", device="auto"):
        if torch is None:
            raise RuntimeError(f"online inference needs torch and transformers (pip install -r requirements.txt): {_IMPORT_ERROR}")
        w = Path(weights_dir)
        self.weights = load_weights(w)            # validates files, shapes and mode names (WeightsError)
        self.meta = self.weights.meta
        self.mode = mode
        self.weights.theta(mode)
        if not (w / "pca.pt").is_file():
            raise WeightsError(f"missing {w / 'pca.pt'} (copy RES_DIR/pca.pt from collect_exits.py into the weights folder)")
        pca = torch.load(w / "pca.pt", map_location="cpu")
        self.mu = [m.float().numpy() for m in pca["mu"]]
        self.V = [v.float().numpy()[:, :self.meta["pca_dim"]] for v in pca["V"]]
        self.layers = tuple(pca.get("layers", self.meta["layers"]))
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                log.warning("CUDA is not available: running on CPU (slow; fine for a smoke test, not for evaluation)")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        dtype = torch.float16 if device != "cpu" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        n_layers = self.model.config.num_hidden_layers
        if max(self.layers) > n_layers:
            raise WeightsError(f"the weights read layers {self.layers} but {model_dir} has only {n_layers} layers; "
                               "re-run collect_exits.py and export_policy.py for this model")
        self.device = device
        self.eos = {self.tok.eos_token_id}
        if "<|im_end|>" in self.tok.get_vocab():
            self.eos.add(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self.think_end = self.tok.convert_tokens_to_ids("</think>")
        self.enc = lambda s: self.tok.encode(s, add_special_tokens=False)

    # ---- free state -----------------------------------------------------------------
    def _features(self, hs, lp_prev, ent_prev, t, think_len):
        parts = []
        for li, l in enumerate(self.layers):
            h = hs[l][0, -1].float().cpu().numpy()
            parts.append(((h - self.mu[li]) @ self.V[li]).astype(np.float16).astype(np.float32))
        return np.concatenate(parts + [tail_features(t, lp_prev, ent_prev, think_len)])

    def _exit_answer(self, seq):
        ids = torch.tensor([seq + self.enc(NUDGE)], device=self.device)
        out, past, text, n = [], None, "", 0
        with torch.inference_mode():
            o = self.model(input_ids=ids, use_cache=True)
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
    def solve(self, question, seed=103303, cap=512, debug=False):
        t0 = time.perf_counter()
        prefix = list(self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=question)}],
                                                   tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False)) + self.enc("<think>\n")
        torch.manual_seed(seed)
        with torch.inference_mode():
            g = self.model.generate(input_ids=torch.tensor([prefix], device=self.device), max_new_tokens=self.meta["think_tokens"],
                                    do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                                    eos_token_id=list(self.eos) + [self.think_end], pad_token_id=self.tok.eos_token_id)
        think = g[0, len(prefix):].tolist()
        ended = bool(think) and think[-1] == self.think_end
        ctx = prefix + think + self.enc("\n\n" if ended else "\n</think>\n\n")
        ans, lp_prev, ent_prev = [], [0.0], [0.0]
        rule = StopRule(self.weights, self.mode)
        with torch.inference_mode():
            o = self.model(input_ids=torch.tensor([ctx], device=self.device), use_cache=True, output_hidden_states=True)
            for t in range(cap):
                x = self._features(o.hidden_states, lp_prev, ent_prev, t, len(think))
                if rule.step(x):                                     # STOP
                    a, n_exit = self._exit_answer(ctx + ans)
                    r = dict(answer=a, action="stop", stop_at=t, tokens=len(think) + t + n_exit, seconds=time.perf_counter() - t0)
                    if debug: r.update(prompt_ids=prefix, think_ids=think, answer_ids=ans)
                    return r
                logits = o.logits[0, -1].float(); logp = logits.log_softmax(-1)
                y = int(logits.argmax())                             # CONTINUE (greedy, as in v60)
                if y in self.eos:
                    break
                ans.append(y)
                lp_prev.append(float(logp[y])); ent_prev.append(float(-(logp.exp() * logp).sum()))
                o = self.model(input_ids=torch.tensor([[y]], device=self.device), past_key_values=o.past_key_values,
                               use_cache=True, output_hidden_states=True)
        text = self.tok.decode(ans, skip_special_tokens=True)
        a = last_boxed(text)
        n_exit = 0
        if a is None:
            a, n_exit = self._exit_answer(ctx + ans)
        r = dict(answer=a, action="natural_end", stop_at=len(ans), tokens=len(think) + len(ans) + n_exit, seconds=time.perf_counter() - t0)
        if debug: r.update(prompt_ids=prefix, think_ids=think, answer_ids=ans)
        return r


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run Qwen3 with the VoC v68 token-level STOP/CONTINUE controller.")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF model id or local folder (default: Qwen/Qwen3-0.6B)")
    ap.add_argument("--weights", default=str(Path(__file__).resolve().parent.parent / "model"), help="folder with voc_v68_controller.{json,npz} and pca.pt")
    ap.add_argument("--mode", default="balanced", choices=list(MODES))
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--question", help="a single question")
    src.add_argument("--jsonl", help='file with one {"id": ..., "question": ...} per line')
    ap.add_argument("--out", help="write one JSON result per line here (with --jsonl)")
    ap.add_argument("--seed", type=int, default=103303)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if a.jsonl and not Path(a.jsonl).is_file():
        ap.error(f"--jsonl file not found: {a.jsonl}")
    try:
        c = Controller(a.model, a.weights, a.mode, a.device)
    except (WeightsError, RuntimeError, OSError) as e:
        log.error("%s", e); return 2
    if a.question:
        print(json.dumps(c.solve(a.question, a.seed), ensure_ascii=False, indent=1)); return 0
    out = open(a.out, "w") if a.out else None
    n_err = 0
    with open(a.jsonl) as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            q = None
            try:
                q = json.loads(line)
                if "question" not in q:
                    raise KeyError("missing field 'question'")
                r = dict(id=q.get("id", ln), **c.solve(q["question"], a.seed))
            except Exception as e:  # keep going: one bad line must not lose a long batch
                n_err += 1
                log.error("line %d: %s: %s", ln, type(e).__name__, e)
                r = dict(id=q.get("id", ln) if isinstance(q, dict) else ln, error=f"{type(e).__name__}: {e}")
            s = json.dumps(r, ensure_ascii=False); print(s, flush=True)
            if out: out.write(s + "\n"); out.flush()
    if out: out.close()
    if n_err:
        log.warning("%d line(s) failed; see the 'error' field in the output", n_err)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
