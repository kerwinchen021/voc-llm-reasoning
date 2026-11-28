"""Local MLX: reasoning-conditioned answer scores. For each question, every distinct boxed answer among its samples is scored
under every sample's own reasoning: log P(answer | prompt + think_i + closing + 'The final answer is $\\boxed{').
Prefill only. Writes cross_scores.jsonl (resumable)."""
import json
from collections import defaultdict
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
HERE = Path(__file__).resolve().parent
MODEL = Path.home() / "Library/Application Support/VoC Runtime/project/work/p12-qwen-fp16"
PROMPT = ("Solve the following mathematics problem. Reason carefully and explain your complete "
          "solution. End with the final answer in \\boxed{{}}.\n\nProblem:\n{question}")
model, tok = load(str(MODEL))
qs = {json.loads(l)["id"]: json.loads(l) for f in ("cohort477.jsonl", "cohort623.jsonl") for l in (HERE / f).open()}
S = defaultdict(list)
for l in (HERE / "samples.jsonl").open():
    d = json.loads(l); S[d["id"]].append(d)
out = HERE / "cross_scores.jsonl"; done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set(); w = out.open("a")
for qid, ss in S.items():
    if qid in done: continue
    base = tok.apply_chat_template([{"role": "user", "content": PROMPT.format(question=qs[qid]["question"])}], add_generation_prompt=True,
                                   enable_thinking=True, tokenize=False)
    cands = sorted({s["boxed"].strip() for s in ss if s["boxed"]})
    M = {}
    for s in ss:
        pre = base + s["think"] + ("" if s["closed"] else "\n</think>\n\n") + "The final answer is $\\boxed{"
        pids = tok.encode(pre, add_special_tokens=False); row = {}
        for a in cands:
            cids = tok.encode(pre + a + "}$", add_special_tokens=False)[len(pids):]
            lp = model(mx.array([pids + cids]))[0, len(pids) - 1:-1].astype(mx.float32)
            lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            v = mx.take_along_axis(lp, mx.array(cids)[:, None], axis=-1)[:, 0].tolist()
            row[a] = dict(sum=float(sum(v)), mean=float(sum(v) / len(v)))
        M[s["k"]] = row
    w.write(json.dumps(dict(id=qid, cands=cands, scores=M)) + "\n"); w.flush()
print("done")
