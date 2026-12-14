"""No-GPU preview of per-step metareasoning on existing data (ext-baselines-a native-thinking probes).

Every 64 tokens of native thinking (up to 1,024) the ext-A run recorded a greedy short trial answer (<=24 tokens)
with its log-probs. Treat each grid point t as a decision state with actions STOP (answer = that probe) and
CONTINUE (think 64 more tokens). Probing to observe the state is charged at every visited checkpoint.
Controller: same recipe as v61 (5 bootstrap linear heads, squared + pairwise logistic loss; CONTINUE by fitted-Q
iteration). 2-fold cross-fitting by question; exact policy expectations; compared per (cohort, seed) cell with
Original70 (same seeds, RTX 4090) and with v60 p64_c512 (voc-batch-4, same seeds).
"""
import hashlib, json, math, sys, glob
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; RUN = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(RUN / "ext-baselines-a/analysis"))
from v61_analyze import Heads
import eval_external as ee

def conf(p): return math.exp(sum(p["lp"]) / len(p["lp"])) if p["lp"] else 0.0

def states(r):
    """Ordered decision states: (t, x, stop_correct, stop_cost)."""
    pm = {p["t"]: p for p in r["probes"]}; L = r["thought_len"]
    ts = [t for t in r["grid"] if t % 64 == 0] + ([L] if L not in r["grid"] else [])
    ts = sorted(set(t for t in ts if t in pm))
    out, paid, prev, run = [], 0, None, 0
    for t in ts:
        p = pm[t]; paid += p["n"]
        run = run + 1 if (p["pred"] is not None and p["pred"] == prev) else 0; prev = p["pred"]
        x = [math.log(t), conf(p), math.exp(p["lp"][0]) if p["lp"] else 0, p["ent0"] or 0, p["n"], float(p["pred"] is None),
             min(run, 4), float(t == L and r["think_finish"] != "length")]
        out.append((t, np.array(x), float(p["correct"]), float(t + paid)))
    return out

def table(keys, rows):
    return {k: states(rows[k]) for k in keys}

def design(S, lam, model):
    X, Y, M, G = [], [], [], []
    for k, ss in S.items():
        for i, (t, x, c, cost) in enumerate(ss):
            y = np.array([c - lam * cost / 1024, 0.]); m = np.array([1., 0.])
            if i + 1 < len(ss) and model is not None:
                q = model.predict(ss[i + 1][1][None])[0]
                y[1] = q[0] if i + 2 == len(ss) else max(q); m[1] = 1
            X.append(x); Y.append(y); M.append(m); G.append(k[0])
    return np.array(X), np.array(Y), np.array(M), np.array(G)

def fit(S, lam):
    model = None
    for _ in range(4):
        X, Y, M, G = design(S, lam, model); model = Heads(epochs=150).fit(X, Y, M, G)
    return model

def value(ss, model, lam, T=None, oracle=False):
    def go(i):
        t, x, c, cost = ss[i]
        if i + 1 == len(ss): return (c, cost)
        nxt = go(i + 1)
        if oracle:
            return (c, cost) if c - lam * cost / 1024 >= nxt[0] - lam * nxt[1] / 1024 else nxt
        q = model.predict(x[None])[0]
        if T is None: p = 1.0 if q[0] >= q[1] else 0.0
        else: z = (q - q.max()) / T; e = np.exp(z); p = e[0] / e.sum()
        return (p * c + (1 - p) * nxt[0], p * cost + (1 - p) * nxt[1])
    return go(0)

def fold(q): return int(hashlib.sha256(("v61-fold/" + q).encode()).hexdigest(), 16) % 2

def main():
    rows, ref, keys = ee.load(str(RUN / "ext-baselines-a/results/out"), [str(RUN / "o70-4090-a/results/out"), str(RUN / "o70-4090-b/results/out")])
    S = table(keys, rows)
    v60 = {}
    for f in glob.glob(str(RUN / "voc-batch-4/results/out/batches/p64_c512/*/*.json")):
        b = json.load(open(f))
        for r in b["arm"]["rows"]: v60[(r["id"], r["seed"])] = (float(r["correct"]), float(r["output_tokens"]))
    report = dict(configs=[])
    for lam in (0.1, 0.3, 1.0, 3.0):
        for D in ([64, 128, 256, 550] if lam == 0.1 else [550]):
            cells = defaultdict(lambda: defaultdict(lambda: np.zeros(3)))
            for f in (0, 1):
                tq = sorted({k[0] for k in keys if fold(k[0]) != f})
                pick = set(np.random.default_rng(7 + f).choice(tq, size=min(D, len(tq)), replace=False))
                model = fit({k: v for k, v in S.items() if k[0] in pick}, lam)
                for k in keys:
                    if fold(k[0]) != f: continue
                    cell = (rows[k]["panel"], k[1]); ss = S[k]
                    pol = {"greedy": value(ss, model, lam), "softmax T=0.05": value(ss, model, lam, 0.05), "oracle": value(ss, model, lam, oracle=True),
                           "Original70": (float(ref[k]["correct"]), float(ref[k]["cost"]))}
                    if k in v60: pol["v60 p64_c512"] = v60[k]
                    for name, (c, cost) in pol.items(): cells[name][cell] += (c, cost, 1)
            out = {}
            for name, cc in cells.items():
                per = {}
                for cell, (c, cost, n) in cc.items():
                    o = cells["Original70"][cell]
                    d = 100 * (c / n - o[0] / o[2]); sv = 100 * (1 - cost / o[1])
                    per[f"{cell[0]}/{cell[1]}"] = dict(acc=round(100 * c / n, 2), tokens=round(cost / n, 1), delta_pp=round(d, 2), saving_pct=round(sv, 1), passes=d >= .1 and sv >= 50)
                tot = np.sum(list(cc.values()), axis=0)
                out[name] = dict(acc=round(100 * tot[0] / tot[2], 2), tokens=round(tot[1] / tot[2], 1), cells_passed=sum(v["passes"] for v in per.values()), cells=len(per), per_cell=per)
            report["configs"].append(dict(lam=lam, D=D, policies=out))
            print(f"lam={lam} D={D}: " + " | ".join(f"{n} {v['acc']}%/{v['tokens']:.0f} pass {v['cells_passed']}/{v['cells']}" for n, v in out.items()), flush=True)
    (HERE / "PREVIEW_PERSTEP_PROBES.json").write_text(json.dumps(report, indent=1, default=float))

if __name__ == "__main__":
    main()
