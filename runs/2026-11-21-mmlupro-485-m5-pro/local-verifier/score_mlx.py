"""Local (Apple MLX) answer-likelihood scoring: for every distinct candidate answer of a question, log P(candidate | question)
with thinking closed, read after 'The final answer is $\\boxed{'. No generation. Resumable; writes scores.jsonl."""
import json, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
HERE = Path(__file__).resolve().parent
MODEL = Path.home() / "Library/Application Support/VoC Runtime/project/work/p12-qwen-fp16"
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
model, tok = load(str(MODEL))
out = HERE / "scores.jsonl"; done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
rows = [json.loads(l) for l in (HERE / "candidates.jsonl").open()]
if "--smoke" in sys.argv: rows = rows[:5]
t0 = time.time(); w = out.open("a")
for i, r in enumerate(rows):
    if r["id"] in done: continue
    pre = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=r["question"])}], add_generation_prompt=True,
                                  enable_thinking=False, tokenize=False) + "The final answer is $\\boxed{"
    pids = tok.encode(pre, add_special_tokens=False); res = {}
    for a in r["cands"]:
        cids = tok.encode(pre + a + "}$", add_special_tokens=False)[len(pids):]
        ids = mx.array([pids + cids])
        lp = model(ids)[0, len(pids) - 1:-1].astype(mx.float32)
        lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
        tl = mx.take_along_axis(lp, mx.array(cids)[:, None], axis=-1)[:, 0]
        mx.eval(tl); v = tl.tolist()
        res[a] = dict(sum=float(sum(v)), mean=float(sum(v) / len(v)), first=float(v[0]), n=len(v))
    w.write(json.dumps(dict(id=r["id"], scores=res)) + "\n"); w.flush()
    if i % 50 == 0: print(i, len(rows), f"{time.time() - t0:.0f}s", flush=True)
print("done", len(rows), f"{time.time() - t0:.0f}s")
