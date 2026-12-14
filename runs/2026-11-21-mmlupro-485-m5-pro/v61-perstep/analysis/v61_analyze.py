"""v61 per-step VoC: fit the controller, replay sequential policies, and measure the scaling law (offline).

Input: the counterfactual tables written by run_v61_collect.py (batches/<panel>/<nnn>-<seed>.json).
At every checkpoint t (64/128/256) the available actions are STOP, VERIFY (thinking still open),
RESTART, and CONTINUE (move to the next checkpoint; not at the last one). Terminal outcomes are observed;
CONTINUE values come from fitted-Q iteration (backward over checkpoints).

Utility of a terminal action = correct - lam * total_generated_tokens / 1024 (lam = 0.1 primary, as in the paper).
Controller = 5 bootstrap linear heads per action (squared error + 0.2 * pairwise logistic ranking loss), averaged.
Policies are evaluated by exact expectation over their action probabilities (no sampling noise):
  greedy, Softmax(T) over standardized Q, and the hindsight oracle (upper bound).
Evaluation: 2-fold cross-fitting by question on the development cohorts; training set = other fold
(+ the TabMWP-train pool), subsampled to D questions. Budget B = number of checkpoints usable (1/2/3).
Reliability rho = training-side out-of-fold RMSE of action advantages.
"""
import argparse, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ACTIONS = ("STOP", "VERIFY", "RESTART", "CONTINUE")
CKPT = (64, 128, 256)
TEMPS = (0.02, 0.05, 0.1, 0.2, 0.5)
USE_PROBE = False   # set by --probe: observe each visited checkpoint with a <=24-token trial answer (billed)


def load(out_dirs):
    rows = []
    for d in out_dirs:
        for f in sorted(Path(d).glob("batches/*/*.json")):
            b = json.loads(f.read_text())
            for qid, r in zip(b["ids"], b["rows"], strict=True):
                rows.append(dict(panel=b["panel"], id=qid, seed=b["seed"], **r))
    return rows


def state_x(c, t):
    s = c["signals"]
    sig = [s.get(k, 0.0) for k in ("lp_mean", "lp_min", "ent_mean", "lp_tail", "ent_tail")] if s.get("n") else [0.0] * 5
    x = list(c["features"]) + [math.log(t)] + sig + [float(c["finish"] != "length")]
    if USE_PROBE:
        p = c.get("probe") or {}
        lp = p.get("lp") or []
        x += [math.exp(p["conf"]) if p.get("conf") is not None else 0.0, math.exp(lp[0]) if lp else 0.0,
              p.get("ent0") or 0.0, float(p.get("n", 0)), float(not lp)]
    return np.array(x, dtype=float)


def probe_paid(r, t):
    """Probe tokens spent to observe every visited checkpoint up to and including t."""
    if not USE_PROBE:
        return 0.0
    return float(sum((r["checkpoints"][str(u)].get("probe") or {}).get("n", 0) for u in CKPT if u <= t))


def terminal(r, t, a, lam):
    c = r["checkpoints"][str(t)]
    if a == "STOP":
        o = c["stop"]; cost = o["cost"]
    elif a == "VERIFY":
        o = c["verify"]
        if o is None: return None
        cost = o["cost"]
    elif a == "RESTART":
        o = r["restart"]; cost = c["reasoning"] + o["cost"]
    cost += probe_paid(r, t)
    return (float(o["correct"]), float(cost), float(o["correct"]) - lam * cost / 1024)


def avail(r, i, B):
    t = CKPT[i]; c = r["checkpoints"][str(t)]
    acts = ["STOP", "RESTART"] + (["VERIFY"] if c["verify"] is not None else [])
    if i + 1 < B and c["finish"] == "length":
        acts.append("CONTINUE")
    return acts


class Heads:
    """5 bootstrap linear heads per action; squared error + 0.2 * pairwise logistic ranking loss."""
    def __init__(self, seed=42, heads=5, epochs=300, lr=0.01, rank=0.2, l2=1e-3):
        self.seed, self.H, self.E, self.lr, self.rank, self.l2 = seed, heads, epochs, lr, rank, l2

    def fit(self, X, Y, M, groups):
        # X: n x d states, Y: n x A targets, M: n x A mask (action available & labelled), groups: question ids
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        rng = np.random.default_rng(self.seed); uq = np.unique(groups); self.W = []
        for h in range(self.H):
            pick = rng.choice(uq, size=len(uq), replace=True)
            idx = np.concatenate([np.flatnonzero(groups == g) for g in pick])
            Zb, Yb, Mb = Z[idx], Y[idx], M[idx]
            W = np.zeros((Z.shape[1], Y.shape[1]))
            for e in range(self.E):
                lr = self.lr / (1 + e / 100)
                P = Zb @ W
                G = 2 * Mb * (P - Yb) / max(1, Mb.sum())
                A = Y.shape[1]
                for i in range(A):
                    for j in range(i + 1, A):
                        both = Mb[:, i] * Mb[:, j]
                        if not both.any(): continue
                        diff = Yb[:, i] - Yb[:, j]; s = np.sign(diff); w = both * np.minimum(1, np.abs(diff) / 0.05)
                        m = s * (P[:, i] - P[:, j])
                        g = -self.rank * w * s / (1 + np.exp(np.clip(m, -30, 30))) / max(1, both.sum())
                        G[:, i] += g; G[:, j] -= g
                grad = np.clip(Zb.T @ G, -10, 10); grad[1:] += self.l2 * W[1:]
                W -= lr * grad
            self.W.append(W)
        return self

    def predict(self, X):
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        return np.mean([Z @ W for W in self.W], axis=0)


def build(rows, B, lam, model=None):
    """Design matrices over (row, checkpoint) states; CONTINUE target from fitted-Q iteration if model given."""
    X, Y, M, G, key = [], [], [], [], []
    for r in rows:
        for i in range(B):
            t = CKPT[i]; c = r["checkpoints"][str(t)]
            y = np.zeros(len(ACTIONS)); m = np.zeros(len(ACTIONS))
            for a in avail(r, i, B):
                k = ACTIONS.index(a)
                if a == "CONTINUE":
                    if model is None: continue
                    nxt = state_x(r["checkpoints"][str(CKPT[i + 1])], CKPT[i + 1])
                    q = model.predict(nxt[None])[0]; nav = avail(r, i + 1, B)
                    y[k] = max(q[ACTIONS.index(b)] for b in nav); m[k] = 1
                else:
                    y[k] = terminal(r, t, a, lam)[2]; m[k] = 1
            X.append(state_x(c, t)); Y.append(y); M.append(m); G.append(r["id"]); key.append((id(r), i))
            if c["finish"] != "length": break
    return np.array(X), np.array(Y), np.array(M), np.array(G), key


def fit_controller(rows, B, lam, seed=42):
    X, Y, M, G, _ = build(rows, B, lam)
    model = Heads(seed).fit(X, Y, M, G)
    for _ in range(2):  # fitted-Q iteration for CONTINUE
        X, Y, M, G, _ = build(rows, B, lam, model)
        model = Heads(seed).fit(X, Y, M, G)
    return model


def oof_rmse(rows, B, lam, k=5):
    """Training-side reliability: out-of-fold RMSE of advantages (Q_a - mean_a Q) on terminal actions."""
    ids = sorted({r["id"] for r in rows}); errs = []
    fold = {q: int(hashlib.sha256(("oof/" + q).encode()).hexdigest(), 16) % k for q in ids}
    for f in range(k):
        tr = [r for r in rows if fold[r["id"]] != f]; te = [r for r in rows if fold[r["id"]] == f]
        if not tr or not te: continue
        m = fit_controller(tr, B, lam)
        X, Y, Mk, _, _ = build(te, B, lam)
        P = m.predict(X); term = Mk.copy(); term[:, ACTIONS.index("CONTINUE")] = 0
        for p, y, mm in zip(P, Y, term):
            sel = mm > 0
            if sel.sum() < 2: continue
            errs.extend(((p[sel] - p[sel].mean()) - (y[sel] - y[sel].mean())) ** 2)
    return float(np.sqrt(np.mean(errs))) if errs else float("nan")


def policy_value(r, model, B, lam, T, oracle=False):
    """Exact expectation of (correct, cost) for a sequential policy from checkpoint 0."""
    def go(i):
        t = CKPT[i]; c = r["checkpoints"][str(t)]; acts = avail(r, i, B)
        outs = {}
        for a in acts:
            outs[a] = go(i + 1) if a == "CONTINUE" else terminal(r, t, a, lam)[:2]
        if oracle:
            best = max(acts, key=lambda a: outs[a][0] - lam * outs[a][1] / 1024)
            return outs[best]
        q = model.predict(state_x(c, t)[None])[0]; qa = np.array([q[ACTIONS.index(a)] for a in acts])
        if T is None:
            p = np.zeros(len(acts)); p[int(np.argmax(qa))] = 1
        else:
            z = (qa - qa.max()) / T; p = np.exp(z); p /= p.sum()
        return tuple(sum(pi * outs[a][j] for pi, a in zip(p, acts)) for j in (0, 1))
    return go(0)


def fold_of(qid):
    return int(hashlib.sha256(("v61-fold/" + qid).encode()).hexdigest(), 16) % 2


def evaluate(rows, train_pool, D, B, lam, seed=0):
    """2-fold cross-fitting on dev questions; returns per-(panel, seed) sums for each policy."""
    dev = [r for r in rows if r["panel"] in ("mmlupro477", "tabmwp623")]
    res = defaultdict(lambda: np.zeros(3)); rhos = []
    for f in (0, 1):
        tr_q = sorted({r["id"] for r in dev if fold_of(r["id"]) != f} | {r["id"] for r in train_pool})
        rng = np.random.default_rng(seed + 17 * f)
        keep = set(rng.choice(tr_q, size=min(D, len(tr_q)), replace=False))
        tr = [r for r in dev + train_pool if r["id"] in keep and (r["panel"] not in ("mmlupro477", "tabmwp623") or fold_of(r["id"]) != f)]
        te = [r for r in dev if fold_of(r["id"]) == f]
        model = fit_controller(tr, B, lam); rhos.append(oof_rmse(tr, B, lam))
        for r in te:
            cell = (r["panel"], r["seed"])
            o = r["checkpoints"]["64"]["stop"]
            pols = {"v60 (STOP@64)": (float(o["correct"]), float(o["cost"])), "greedy": policy_value(r, model, B, lam, None),
                    "oracle": policy_value(r, model, B, lam, None, oracle=True)}
            for T in TEMPS:
                pols[f"softmax T={T}"] = policy_value(r, model, B, lam, T)
            for name, (acc, cost) in pols.items():
                res[(name,) + cell] += (acc, cost, 1)
    return res, float(np.nanmean(rhos))


def summarize(res, o70, lam):
    out = defaultdict(dict)
    for (name, panel, seed), (acc, cost, n) in res.items():
        o = o70.get((panel, seed))
        d = dict(acc=100 * acc / n, tokens=cost / n, n=int(n))
        if o:
            d.update(delta_pp=d["acc"] - o["acc"], saving_pct=100 * (1 - d["tokens"] / o["tokens"]))
            d["passes"] = d["delta_pp"] >= 0.10 and d["saving_pct"] >= 50
        d["utility"] = d["acc"] / 100 - lam * d["tokens"] / 1024
        out[name][f"{panel}/{seed}"] = d
    return out


def load_o70(dirs):
    agg = defaultdict(lambda: [0, 0, 0])
    for d in dirs:
        for f in Path(d).glob("batches/*/*.json"):
            b = json.loads(f.read_text())
            for r in b["arms"]["original70"]["rows"]:
                a = agg[(b["panel"], r["seed"])]; a[0] += bool(r["correct"]); a[1] += r["full_generated_tokens"]; a[2] += 1
    return {k: dict(acc=100 * v[0] / v[2], tokens=v[1] / v[2]) for k, v in agg.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", nargs="+", required=True); ap.add_argument("--o70", nargs="*", default=[])
    ap.add_argument("--out", required=True); ap.add_argument("--lam", type=float, default=0.1); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--probe", action="store_true", help="probe-informed controller (pays the trial-answer tokens)")
    a = ap.parse_args()
    global USE_PROBE
    USE_PROBE = a.probe
    rows = load(a.data); o70 = load_o70(a.o70)
    pool = [r for r in rows if r["panel"] not in ("mmlupro477", "tabmwp623")]
    dev_q = len({r["id"] for r in rows if r["panel"] in ("mmlupro477", "tabmwp623")})
    Ds = [32, 64] if a.quick else [32, 64, 128, 256, 512, 1024]
    Ds = [d for d in Ds if d <= dev_q // 2 + len({r["id"] for r in pool})] or [dev_q // 2]
    Bs = [1, 2, 3]
    report = dict(lam=a.lam, probe=USE_PROBE, rows=len(rows), configs=[])
    for B in Bs:
        for D in Ds:
            res, rho = evaluate(rows, pool, D, B, a.lam)
            s = summarize(res, o70, a.lam)
            pooled = {k: dict(utility=np.mean([c["utility"] for c in v.values()]),
                              acc=np.mean([c["acc"] for c in v.values()]), tokens=np.mean([c["tokens"] for c in v.values()]),
                              cells_passed=sum(bool(c.get("passes")) for c in v.values()), cells=len(v)) for k, v in s.items()}
            best_T = max(TEMPS, key=lambda T: pooled[f"softmax T={T}"]["utility"])
            report["configs"].append(dict(D=D, B=B, rho=rho, cells=s, pooled=pooled, best_T=best_T,
                                          net_gain_best_softmax=pooled[f"softmax T={best_T}"]["utility"] - pooled["greedy"]["utility"]))
            g = pooled["greedy"]; v = pooled["v60 (STOP@64)"]; o = pooled["oracle"]
            print(f"B={B} D={D:5d} rho={rho:.3f} | v60 {v['acc']:.2f}%/{v['tokens']:.0f} | greedy {g['acc']:.2f}%/{g['tokens']:.0f} pass {g['cells_passed']}/{g['cells']} "
                  f"| oracle {o['acc']:.2f}%/{o['tokens']:.0f} | best T={best_T} net {report['configs'][-1]['net_gain_best_softmax']:+.4f}", flush=True)
    # scaling-law fits: (1) greedy regret-to-oracle vs D (power law) per B; (2) T*/net gain vs (log D, B, rho); leave-one-B-out rule
    C = report["configs"]; law = {}
    for B in Bs:
        pts = [(c["D"], c["pooled"]["oracle"]["utility"] - c["pooled"]["greedy"]["utility"]) for c in C if c["B"] == B]
        pts = [(d, max(r, 1e-6)) for d, r in pts]
        if len(pts) >= 3:
            x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts]); b, a0 = np.polyfit(x, y, 1)
            law[f"B={B}"] = dict(regret_vs_D_exponent=float(b), points=pts)
    feats = np.array([[1, math.log(c["D"]), c["B"], c["rho"]] for c in C]); tstar = np.log([c["best_T"] for c in C])
    loo = []
    for B in Bs:
        tr = [i for i, c in enumerate(C) if c["B"] != B]; te = [i for i, c in enumerate(C) if c["B"] == B]
        if len(tr) >= 4 and te:
            w = np.linalg.lstsq(feats[tr], tstar[tr], rcond=None)[0]
            for i in te:
                Tp = math.exp(feats[i] @ w); Tn = min(TEMPS, key=lambda T: abs(math.log(T) - math.log(Tp)))
                c = C[i]; loo.append(dict(B=B, D=c["D"], predicted_T=Tn, regret_rule=c["pooled"][f"softmax T={c['best_T']}"]["utility"] - c["pooled"][f"softmax T={Tn}"]["utility"],
                                          regret_greedy=c["pooled"][f"softmax T={c['best_T']}"]["utility"] - c["pooled"]["greedy"]["utility"]))
    report["scaling_law"] = dict(regret_power_law=law, leave_one_budget_out=loo,
                                 mean_regret_rule=float(np.mean([l["regret_rule"] for l in loo])) if loo else None,
                                 mean_regret_greedy=float(np.mean([l["regret_greedy"] for l in loo])) if loo else None)
    Path(a.out).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report["scaling_law"], indent=1, default=float)[:1500])


if __name__ == "__main__":
    main()
