"""v61 per-step data -> the three original claims (offline, no GPU).
C1 value of next computation: one-step decomposition V(pi_T)-Q_greedy = correction - sacrifice at every visited
   greedy state, plus a cross-seed label-noise ceiling (choose by seed A labels, score on seed B).
C2 when is randomness worth it: T* rule already in V61_REPORT_*; here we add whether correction>sacrifice anywhere.
C3 total cost under an accuracy floor: collection tokens per training question, inference tokens per request,
   break-even M vs Original70 and vs the zero-training fixed policies (STOP@64/128/256)."""
import json, sys, math
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import v61_analyze as V
LAM = 0.1; R = Path(__file__).parent.parent
rows = V.load([R / "results/out"]); dev = [r for r in rows if r["panel"] in ("mmlupro477", "tabmwp623")]
pool = [r for r in rows if r not in dev]

def collect_tokens(r):
    n = 256 if r["checkpoints"]["64"]["finish"] == "length" else r["checkpoints"]["64"]["reasoning"]
    n = max(c["reasoning"] for c in r["checkpoints"].values())
    for t in V.CKPT:
        c = r["checkpoints"][str(t)]
        n += c["stop"]["cost"] - c["reasoning"]
        if c["verify"]: n += c["verify"]["cost"] - c["reasoning"]
    return n + r["restart"]["cost"]

def U(o): return o[0] - LAM * o[1] / 1024

# ---- C1: label-noise ceiling (cross-seed) ----
by = defaultdict(dict)
for r in dev: by[(r["panel"], r["id"])][r["seed"]] = r
pairs = [v for v in by.values() if len(v) == 2]
sig, tot, honest, greedyfix, oracle_in = [], [], [], [], []
for v in pairs:
    a, b = v.values()
    acts = [x for x in ("STOP", "VERIFY", "RESTART") if V.terminal(a, 64, x, LAM) and V.terminal(b, 64, x, LAM)]
    if len(acts) < 2: continue
    ua = np.array([V.terminal(a, 64, x, LAM)[2] for x in acts]); ub = np.array([V.terminal(b, 64, x, LAM)[2] for x in acts])
    da, db = ua - ua.mean(), ub - ub.mean(); sig.append(float(da @ db) / len(acts)); tot.append(float(da @ da) / len(acts))
    honest.append(ub[int(np.argmax(ua))]); greedyfix.append(ub[0]); oracle_in.append(ub.max())
c1_noise = dict(questions=len(sig), signal_fraction_of_advantage_variance=float(np.mean(sig) / np.mean(tot)),
                stop64_utility=float(np.mean(greedyfix)), cross_seed_oracle_utility=float(np.mean(honest)),
                in_sample_oracle_utility=float(np.mean(oracle_in)))
print("C1 noise", c1_noise, flush=True)

# ---- C1/C2: one-step correction - sacrifice on visited greedy states ----
def onestep(r, model, B):
    out = []; i = 0
    while True:
        t = V.CKPT[i]; c = r["checkpoints"][str(t)]; acts = V.avail(r, i, B)
        q = model.predict(V.state_x(c, t)[None])[0]; qh = np.array([q[V.ACTIONS.index(x)] for x in acts])
        def val(x):
            if x != "CONTINUE": return V.terminal(r, t, x, LAM)[2]
            return U(greedy_from(r, model, B, i + 1))
        qt = np.array([val(x) for x in acts]); g = int(np.argmax(qh)); out.append((qh, qt, g))
        if acts[g] != "CONTINUE": return out
        i += 1
def greedy_from(r, model, B, i):
    t = V.CKPT[i]; c = r["checkpoints"][str(t)]; acts = V.avail(r, i, B)
    q = model.predict(V.state_x(c, t)[None])[0]; x = acts[int(np.argmax([q[V.ACTIONS.index(a)] for a in acts]))]
    return greedy_from(r, model, B, i + 1) if x == "CONTINUE" else V.terminal(r, t, x, LAM)[:2]

decomp = []
for B in (1, 2, 3):
    for D in (32, 128, 512, 1024):
        acc = defaultdict(lambda: np.zeros(3)); n = 0
        for f in (0, 1):
            trq = sorted({r["id"] for r in dev if V.fold_of(r["id"]) != f} | {r["id"] for r in pool})
            keep = set(np.random.default_rng(17 * f).choice(trq, size=min(D, len(trq)), replace=False))
            tr = [r for r in dev + pool if r["id"] in keep and (r in pool or V.fold_of(r["id"]) != f)]
            m = V.fit_controller(tr, B, LAM)
            for r in dev:
                if V.fold_of(r["id"]) != f: continue
                for qh, qt, g in onestep(r, m, B):
                    sd = qh.std() + 1e-9; e = qh - qt
                    for T in V.TEMPS:
                        z = (qh - qh.max()) / (T * sd if False else T); p = np.exp(z); p /= p.sum()
                        acc[T] += (float(p @ (e[g] - e)), float(p @ (qh[g] - qh)), float(p @ qt - qt[g]))
                    n += 1
        for T in V.TEMPS:
            cor, sac, net = acc[T] / max(n, 1)
            decomp.append(dict(B=B, D=D, T=T, states=n, correction=cor, sacrifice=sac, net=net))
        best = max((d for d in decomp if d["B"] == B and d["D"] == D), key=lambda d: d["net"])
        print(f"C1 B={B} D={D} states={n} best T={best['T']} corr={best['correction']:+.4f} sac={best['sacrifice']:.4f} net={best['net']:+.4f}", flush=True)

# ---- C3: total cost ----
ct = np.mean([collect_tokens(r) for r in rows]); rows_per_q = len(rows) / len({r["id"] for r in rows})
rep = json.loads((R / "V61_REPORT_prefix.json").read_text())
o70 = V.load_o70([R.parent / d for d in ("fresh-validation-v1/o70", "o70") if (R.parent / d).exists()])
def pooled(c, k): return c["pooled"][k]
cands = []
for c in rep["configs"]:
    g = pooled(c, "greedy"); cands.append(dict(name=f"learned greedy B={c['B']} D={c['D']}", acc=g["acc"], tok=g["tokens"], train=c["D"] * rows_per_q * ct))
v = pooled(rep["configs"][0], "v60 (STOP@64)"); cands.append(dict(name="STOP@64 (v60, no training)", acc=v["acc"], tok=v["tokens"], train=0))
fixed = defaultdict(lambda: [0, 0, 0])
for r in dev:
    for t in V.CKPT:
        o = r["checkpoints"][str(t)]["stop"]; f = fixed[t]; f[0] += o["correct"]; f[1] += o["cost"]; f[2] += 1
for t, (a, cst, k) in fixed.items():
    if t != 64: cands.append(dict(name=f"STOP@{t} (no training)", acc=100 * a / k, tok=cst / k, train=0))
frontier = {}
for M in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
    for floor in (43.0, 44.0, 45.0, 46.0):
        ok = [c for c in cands if c["acc"] >= floor]
        if ok:
            b = min(ok, key=lambda c: c["train"] + M * c["tok"]); frontier[f"M={M:.0e} floor={floor}%"] = dict(best=b["name"], total_tokens=b["train"] + M * b["tok"])
learned = [c for c in cands if c["train"] > 0]; s64 = cands[[c["name"] for c in cands].index("STOP@64 (v60, no training)")]
dominated = [c["name"] for c in learned if any(f["train"] == 0 and f["acc"] >= c["acc"] and f["tok"] <= c["tok"] for f in cands)]
c3 = dict(collect_tokens_per_row=float(ct), rows_per_question=rows_per_q, collect_tokens_per_training_question=float(ct * rows_per_q),
          learned_configs=len(learned), learned_dominated_by_a_zero_training_fixed_policy=len(dominated),
          breakeven_vs_STOP64=[dict(name=c["name"], M=(c["train"] / (s64["tok"] - c["tok"]) if c["tok"] < s64["tok"] and c["acc"] >= s64["acc"] else None)) for c in learned],
          global_optimum=frontier, candidates=cands)
print("C3", {k: v for k, v in c3.items() if k not in ("candidates", "breakeven_vs_STOP64", "global_optimum")}, flush=True)
for k, v in frontier.items(): print("  ", k, "->", v["best"])
(R / "THREE_CLAIMS_v61.json").write_text(json.dumps(dict(c1_noise=c1_noise, c1_decomposition=decomp, c3=c3), indent=1, default=float))
