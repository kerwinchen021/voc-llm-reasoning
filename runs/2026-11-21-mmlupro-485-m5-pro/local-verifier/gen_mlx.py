"""Local (Apple MLX) stochastic short-reasoning samples with saved text, for selection / self-verification tests.
For a fixed hash-chosen subset of the dev questions: K samples (temperature 0.6, top-p 0.95, top-k 20 = run sampling),
thinking capped at THINK tokens (closed with </think> if still open), then an answer of at most ANSWER tokens, stopped once
\\boxed{...} closes. Saves texts, token counts and per-token log-probs of the answer. Resumable -> samples.jsonl."""
import hashlib, json, re, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
HERE = Path(__file__).resolve().parent
MODEL = Path.home() / "Library/Application Support/VoC Runtime/project/work/p12-qwen-fp16"
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
K, THINK, ANSWER, N = 4, 256, 256, int(sys.argv[1]) if len(sys.argv) > 1 else 160
model, tok = load(str(MODEL))
qs = [json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()]
qs = sorted(qs, key=lambda q: hashlib.sha256(("local-gen/" + q["id"]).encode()).hexdigest())[:N]
out = HERE / "samples.jsonl"
done = {(d["id"], d["k"]) for d in map(json.loads, out.open())} if out.exists() else set()
w = out.open("a"); t0 = time.time(); ntok = 0
box = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
for qi, q in enumerate(qs):
    base = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=q["question"])}], add_generation_prompt=True,
                                   enable_thinking=True, tokenize=False)
    for k in range(K):
        if (q["id"], k) in done: continue
        mx.random.seed(int(hashlib.sha256(f"{q['id']}/{k}".encode()).hexdigest(), 16) % 2**31)
        samp = make_sampler(temp=0.6, top_p=0.95, top_k=20)
        think = ""; n1 = 0; closed = False
        for r in stream_generate(model, tok, base, max_tokens=THINK, sampler=samp):
            think += r.text; n1 += 1
            if "</think>" in think: closed = True; break
        prompt2 = base + think + ("" if closed else "\n</think>\n\n")
        ans = ""; lps = []; n2 = 0
        for r in stream_generate(model, tok, prompt2, max_tokens=ANSWER, sampler=samp):
            ans += r.text; n2 += 1; lps.append(float(r.logprobs[r.token]))
            if box.search(ans): break
        m = box.findall(ans)
        w.write(json.dumps(dict(id=q["id"], k=k, think=think, closed=closed, answer_text=ans, boxed=m[-1] if m else None,
                                think_tokens=n1, answer_tokens=n2, answer_lp=lps)) + "\n"); w.flush(); ntok += n1 + n2
    if qi % 10 == 0: print(qi, len(qs), f"{time.time() - t0:.0f}s", f"{ntok / max(1, time.time() - t0):.0f} tok/s", flush=True)
print("done", f"{time.time() - t0:.0f}s")
