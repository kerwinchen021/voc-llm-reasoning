"""v62 offline analysis (preregistered in ../PREREGISTRATION.md): per-step controller with hidden-state features,
and the three original claims, for one generator model.

  python3 v62_analyze.py --data ../results-06b/out --tag 06b [--o70 ...] [--quick] [--features prefix|hidden]

State = v61 prefix features (+probe-free) [+ PCA(k) of the residual-stream vectors at the answer-induction position].
PCA is fitted on training-fold states only; k in {8, 32} is chosen inside the training fold (inner 2-fold, greedy utility).
Everything else (actions, utility, controller, cross-fitting, D, B, T grid, lambda) is v61's.
Outputs V62_REPORT_<tag>_<features>.json with: per-config pooled policies, rho, best T, one-step decomposition
(correction / sacrifice / net), hidden-state STOP-correctness probe AUC vs prefix AUC, T* rule (leave-one-budget-out),
and total-cost break-even / global optimum against zero-training fixed STOP@t policies."""
import argparse, hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v61-perstep/analysis"))
import v61_analyze as V

LAM = 0.1
KS = (8, 32)


def load(out):
    rows = []
    for f in sorted(Path(out).glob("batches/*/*.json")):
        b = json.loads(f.read_text())
        H = np.load(Path(out) / b["hidden"]["file"]).astype(np.float32) if "hidden" in b else None
        for j, (qid, r) in enumerate(zip(b["ids"], b["rows"], strict=True)):
            r = dict(panel=b["panel"], id=qid, seed=b["seed"], **r)
            if H is not None:
                for i, t in enumerate(V.CKPT):
                    r["checkpoints"][str(t)]["_h"] = H[j, i].reshape(-1)
            rows.append(r)
    return rows


class Proj:
    """Standardize + PCA fitted on a set of states; writes c['_z'] for every checkpoint of the given rows."""
    def fit(self, rows, k):
        X = np.stack([r["checkpoints"][str(t)]["_h"] for r in rows for t in V.CKPT])
        self.mu = X.mean(0); self.sd = X.std(0) + 1e-3
        Z = (X - self.mu) / self.sd
        _, _, vt = np.linalg.svd(Z[np.random.default_rng(0).permutation(len(Z))[:4000]], full_matrices=False)
        self.W = vt[:k].T; return self

    def apply(self, rows):
        for r in rows:
            for t in V.CKPT:
                c = r["checkpoints"][str(t)]; c["_z"] = ((c["_h"] - self.mu) / self.sd) @ self.W


BASE = V.state_x
def use_hidden(on):
    V.state_x = (lambda c, t: np.r_[BASE(c, t), c["_z"]]) if on else BASE


def greedy_utility(rows, model, B):
    v = [V.policy_value(r, model, B, LAM, None) for r in rows]
    return float(np.mean([a - LAM * c / 1024 for a, c in v]))


def choose_k(tr, B):
    ids = sorted({r["id"] for r in tr}); h = {q: int(hashlib.sha256(("inner/" + q).encode()).hexdigest(), 16) % 2 for q in ids}
    score = {}
    for k in KS:
        s = []
        for f in (0, 1):
            a = [r for r in tr if h[r["id"]] != f]; b = [r for r in tr if h[r["id"]] == f]
            Proj().fit(a, k).apply(a + b); s.append(greedy_utility(b, V.fit_controller(a, B, LAM), B))
        score[k] = float(np.mean(s))
    return max(score, key=score.get), score


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or (~y).all(): return float("nan")
    r = s.argsort().argsort() + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def logit_fit(X, y, l2=1.0, it=300):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1])
    for _ in range(it):  # Newton-free: simple gradient steps on L2-regularized logistic loss
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (p - y) / len(y); g[1:] += l2 * w[1:] / len(y); w -= 0.5 * g
    return lambda Xn: np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w


def onestep(r, model, B):
    """Visited greedy states: (Q-hat over available actions, realized value, greedy index)."""
    out, i = [], 0
    while True:
        t = V.CKPT[i]; c = r["checkpoints"][str(t)]; acts = V.avail(r, i, B)
        q = model.predict(V.state_x(c, t)[None])[0]; qh = np.array([q[V.ACTIONS.index(a)] for a in acts])
        qt = np.array([V.terminal(r, t, a, LAM)[2] if a != "CONTINUE" else
                       (lambda o: o[0] - LAM * o[1] / 1024)(V.policy_value(r, model, B, LAM, None) if False else greedy_from(r, model, B, i + 1))
                       for a in acts])
        g = int(np.argmax(qh)); out.append((qh, qt, g))
        if acts[g] != "CONTINUE": return out
        i += 1


def greedy_from(r, model, B, i):
    t = V.CKPT[i]; c = r["checkpoints"][str(t)]; acts = V.avail(r, i, B)
    q = model.predict(V.state_x(c, t)[None])[0]; a = acts[int(np.argmax([q[V.ACTIONS.index(x)] for x in acts]))]
    return greedy_from(r, model, B, i + 1) if a == "CONTINUE" else V.terminal(r, t, a, LAM)[:2]


def evaluate(rows, pool, D, B, hidden, seed=0):
    dev = [r for r in rows if r not in pool]
    res = defaultdict(lambda: np.zeros(3)); dec = defaultdict(lambda: np.zeros(3)); nstates = 0; rhos, ks = [], []
    probe = dict(y=[], hid=[], pre=[])
    for f in (0, 1):
        tr_q = sorted({r["id"] for r in dev if V.fold_of(r["id"]) != f} | {r["id"] for r in pool})
        keep = set(np.random.default_rng(seed + 17 * f).choice(tr_q, size=min(D, len(tr_q)), replace=False))
        tr = [r for r in dev + pool if r["id"] in keep and (r in pool or V.fold_of(r["id"]) != f)]
        te = [r for r in dev if V.fold_of(r["id"]) == f]
        if hidden:
            k, _ = choose_k(tr, B); ks.append(k); Proj().fit(tr, k).apply(tr + te)
        model = V.fit_controller(tr, B, LAM); rhos.append(V.oof_rmse(tr, B, LAM))
        # STOP-correctness probes at every checkpoint (hidden PCA vs prefix features), fitted on training fold
        if hidden:
            for feat, key in ((lambda c, t: c["_z"], "hid"), (lambda c, t: BASE(c, t), "pre")):
                Xtr = np.array([feat(r["checkpoints"][str(t)], t) for r in tr for t in V.CKPT])
                ytr = np.array([r["checkpoints"][str(t)]["stop"]["correct"] for r in tr for t in V.CKPT], float)
                pr = logit_fit(Xtr, ytr)
                probe[key] += list(pr(np.array([feat(r["checkpoints"][str(t)], t) for r in te for t in V.CKPT])))
            probe["y"] += [r["checkpoints"][str(t)]["stop"]["correct"] for r in te for t in V.CKPT]
        for r in te:
            cell = (r["panel"], r["seed"]); o = r["checkpoints"]["64"]["stop"]
            pols = {"STOP@64": (float(o["correct"]), float(o["cost"])), "greedy": V.policy_value(r, model, B, LAM, None),
                    "oracle": V.policy_value(r, model, B, LAM, None, oracle=True)}
            for T in V.TEMPS: pols[f"softmax T={T}"] = V.policy_value(r, model, B, LAM, T)
            for name, (a, c) in pols.items(): res[(name,) + cell] += (a, c, 1)
            for qh, qt, g in onestep(r, model, B):
                e = qh - qt; nstates += 1
                for T in V.TEMPS:
                    p = np.exp((qh - qh.max()) / T); p /= p.sum()
                    dec[T] += (p @ (e[g] - e), p @ (qh[g] - qh), p @ qt - qt[g])
    decomp = {str(T): dict(zip(("correction", "sacrifice", "net"), (dec[T] / max(nstates, 1)).tolist())) for T in V.TEMPS}
    pa = dict(hidden=auc(probe["y"], probe["hid"]), prefix=auc(probe["y"], probe["pre"])) if hidden else None
    return res, float(np.nanmean(rhos)), decomp, pa, ks


def fixed_policies(dev):
    out = {}
    for t in V.CKPT:
        v = [r["checkpoints"][str(t)]["stop"] for r in dev]
        out[f"STOP@{t}"] = dict(acc=100 * np.mean([x["correct"] for x in v]), tokens=float(np.mean([x["cost"] for x in v])), train=0.0)
    return out


def collect_tokens(r):
    n = max(c["reasoning"] for c in r["checkpoints"].values())
    for t in V.CKPT:
        c = r["checkpoints"][str(t)]; n += c["stop"]["cost"] - c["reasoning"]
        if c["verify"]: n += c["verify"]["cost"] - c["reasoning"]
    return n + r["restart"]["cost"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--o70", nargs="*", default=[]); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--features", choices=("prefix", "hidden"), default="hidden"); ap.add_argument("--out", default="."); ap.add_argument("--Ds", type=int, nargs="*"); ap.add_argument("--Bs", type=int, nargs="*")
    a = ap.parse_args()
    rows = load(a.data); hidden = a.features == "hidden"; use_hidden(hidden)
    pool = [r for r in rows if r["panel"] not in ("mmlupro477", "tabmwp623")]; dev = [r for r in rows if r not in pool]
    o70 = V.load_o70(a.o70)
    Ds = [64, 256] if a.quick else [32, 64, 128, 256, 512, 1024]; Bs = [2, 3] if a.quick else [1, 2, 3]
    Ds, Bs = a.Ds or Ds, a.Bs or Bs
    rep = dict(tag=a.tag, features=a.features, lam=LAM, rows=len(rows), configs=[])
    for B in Bs:
        for D in Ds:
            res, rho, decomp, pa, ks = evaluate(rows, pool, D, B, hidden)
            s = V.summarize(res, o70, LAM)
            pooled = {k: dict(utility=float(np.mean([c["utility"] for c in v.values()])), acc=float(np.mean([c["acc"] for c in v.values()])),
                              tokens=float(np.mean([c["tokens"] for c in v.values()])), cells_passed=sum(bool(c.get("passes")) for c in v.values()),
                              cells=len(v)) for k, v in s.items()}
            bt = max(V.TEMPS, key=lambda T: pooled[f"softmax T={T}"]["utility"])
            rep["configs"].append(dict(D=D, B=B, rho=rho, k=ks, best_T=bt, pooled=pooled, cells=s, decomposition=decomp, probe_auc=pa,
                                       net_gain_best_softmax=pooled[f"softmax T={bt}"]["utility"] - pooled["greedy"]["utility"]))
            g, s64 = pooled["greedy"], pooled["STOP@64"]
            print(f"[{a.tag}/{a.features}] B={B} D={D} rho={rho:.3f} k={ks} | STOP@64 {s64['acc']:.2f}%/{s64['tokens']:.0f} u={s64['utility']:.4f} "
                  f"| greedy {g['acc']:.2f}%/{g['tokens']:.0f} u={g['utility']:.4f} pass {g['cells_passed']}/{g['cells']} | best T={bt} "
                  f"net {rep['configs'][-1]['net_gain_best_softmax']:+.4f} | AUC {pa}", flush=True)
    # claim 2: T* rule, leave-one-budget-out
    C = rep["configs"]; F = np.array([[1, math.log(c["D"]), c["B"], c["rho"]] for c in C]); y = np.log([c["best_T"] for c in C]); loo = []
    for B in Bs:
        tr = [i for i, c in enumerate(C) if c["B"] != B]
        if len(tr) < 4: continue
        w = np.linalg.lstsq(F[tr], y[tr], rcond=None)[0]
        for i, c in enumerate(C):
            if c["B"] != B: continue
            Tn = min(V.TEMPS, key=lambda T: abs(math.log(T) - F[i] @ w)); best = c["pooled"][f"softmax T={c['best_T']}"]["utility"]
            loo.append(dict(B=B, D=c["D"], T=Tn, regret_rule=best - c["pooled"][f"softmax T={Tn}"]["utility"], regret_greedy=best - c["pooled"]["greedy"]["utility"]))
    rep["claim2"] = dict(loo=loo, regret_rule=float(np.mean([l["regret_rule"] for l in loo])) if loo else None,
                         regret_greedy=float(np.mean([l["regret_greedy"] for l in loo])) if loo else None,
                         regret_vs_D={f"B={B}": [(c["D"], c["pooled"]["oracle"]["utility"] - c["pooled"]["greedy"]["utility"]) for c in C if c["B"] == B] for B in Bs})
    # claim 3: total cost under accuracy floors
    per_q = float(np.mean([collect_tokens(r) for r in rows]) * len(rows) / len({r["id"] for r in rows}))
    fx = fixed_policies(dev); cands = [dict(name=k, **v) for k, v in fx.items()]
    cands += [dict(name=f"greedy B={c['B']} D={c['D']}", acc=c["pooled"]["greedy"]["acc"], tokens=c["pooled"]["greedy"]["tokens"], train=c["D"] * per_q) for c in C]
    glob = {}
    for M in (1e2, 1e3, 1e4, 1e5, 1e6, 1e7):
        for floor in sorted({math.floor(fx[k]["acc"] * 10) / 10 for k in fx}):
            ok = [c for c in cands if c["acc"] >= floor]
            b = min(ok, key=lambda c: c["train"] + M * c["tokens"]); glob[f"M={M:.0e} floor={floor}"] = b["name"]
    be = []
    for c in cands:
        if c["train"] == 0: continue
        dom = [f for f in cands if f["train"] == 0 and f["acc"] <= c["acc"] and f["tokens"] > c["tokens"]]
        be.append(dict(name=c["name"], breakeven=[dict(vs=f["name"], M=c["train"] / (f["tokens"] - c["tokens"])) for f in dom]))
    rep["claim3"] = dict(collect_tokens_per_question=per_q, candidates=cands, global_optimum=glob, breakeven=be,
                         learned_wins=sorted({v for v in glob.values() if v.startswith("greedy")}))
    out = Path(a.out) / f"V62_REPORT_{a.tag}_{a.features}.json"; out.write_text(json.dumps(rep, indent=1, default=float))
    print("claim2", rep["claim2"]["regret_rule"], rep["claim2"]["regret_greedy"], "| claim3 learned wins:", rep["claim3"]["learned_wins"], "->", out)


if __name__ == "__main__":
    main()
