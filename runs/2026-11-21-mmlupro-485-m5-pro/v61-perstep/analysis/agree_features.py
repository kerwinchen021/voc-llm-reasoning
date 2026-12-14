"""Cheap answer-informed state: does the <=24-token probe answer agree with the previous checkpoint's probe?
Adds [agree_prev, n_distinct_so_far, stable_run] to the probe-mode state; probe tokens are billed."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import v61_analyze as V
R = Path(__file__).parent.parent
rows = V.load([R / "results/out"])
for r in rows:
    seen = []
    for t in V.CKPT:
        c = r["checkpoints"][str(t)]; a = ((c.get("probe") or {}).get("text") or "").split("}")[0].strip()
        c["_agree"] = float(bool(seen) and a == seen[-1]); seen.append(a)
        c["_distinct"] = float(len(set(seen))); run = 0
        for x in reversed(seen):
            if x == a: run += 1
            else: break
        c["_run"] = float(run)
base = V.state_x
V.USE_PROBE = True
V.state_x = lambda c, t: np.r_[base(c, t), c["_agree"], c["_distinct"], c["_run"]]
dev = [r for r in rows if r["panel"] in ("mmlupro477", "tabmwp623")]; pool = [r for r in rows if r not in dev]
# quick diagnostic: STOP correctness when the probe agrees vs not, at 128/256
for t in (128, 256):
    ag = [r["checkpoints"][str(t)]["stop"]["correct"] for r in dev if r["checkpoints"][str(t)]["_agree"]]
    dis = [r["checkpoints"][str(t)]["stop"]["correct"] for r in dev if not r["checkpoints"][str(t)]["_agree"]]
    print(f"t={t} agree n={len(ag)} acc={np.mean(ag):.3f} | disagree n={len(dis)} acc={np.mean(dis):.3f}", flush=True)
out = []
for B in (2, 3):
    for D in (256, 1024):
        res, _ = V.evaluate(rows, pool, D, B, 0.1)
        s = V.summarize(res, {}, 0.1)
        pooled = {k: dict(acc=np.mean([c["acc"] for c in v.values()]), tokens=np.mean([c["tokens"] for c in v.values()]),
                          utility=np.mean([c["utility"] for c in v.values()])) for k, v in s.items()}
        g = pooled["greedy"]; bt = max(V.TEMPS, key=lambda T: pooled[f"softmax T={T}"]["utility"]); sm = pooled[f"softmax T={bt}"]
        print(f"B={B} D={D} greedy {g['acc']:.2f}%/{g['tokens']:.0f} u={g['utility']:.4f} | best T={bt} {sm['acc']:.2f}%/{sm['tokens']:.0f} u={sm['utility']:.4f}", flush=True)
        out.append(dict(B=B, D=D, pooled=pooled))
(R / "AGREE_FEATURES_v61.json").write_text(json.dumps(out, indent=1, default=float))
