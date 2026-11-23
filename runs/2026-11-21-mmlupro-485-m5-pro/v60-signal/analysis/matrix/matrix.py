"""VoC experiment matrix on CPU (development data), following MATRIX_PLAN.md exactly.

Usage:
  python3 matrix.py --v60 <v60-signal out> --o70 <original70 out> --cohorts c477.jsonl c623.jsonl \
                    --out MATRIX_RESULTS.json [--reveal-holdout]
Without --reveal-holdout only the selection-set (out-of-fold) table and the chosen winner are written;
with it, the winner and v60_full are additionally scored once on the matrix hold-out.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_v60_signal import build, outcome, summarise  # noqa: E402

LAMS = [0.0] + list(np.geomspace(1e-3, 20, 40))
ACTION_SETS = {"stop+cont": ("stop", "v60"), "stop+cont+switch": ("stop", "v60", "o70"), "cont+switch": ("v60", "o70")}
GATE_SAVE = 50.0


def h(tag, pid, mod):
    return int(hashlib.sha256((tag + pid).encode()).hexdigest(), 16) % mod


def holdout(d):
    return h("voc-matrix-holdout/", d["id"], 5) == 0


def cvfold(d):
    return h("voc-matrix-cv/", d["id"], 4)


def saving(sim, data):
    return 1 - sim[:, 1].sum() / sum(d["o70_gen"] for d in data)


# ---------- family B: fixed stop ----------
def fixed(k):
    def run(train, test):
        return np.array([next(((p["stop_ok"], p["stop_gen"]) for p in d["points"] if p["name"] == f"a{k}"),
                              (d["v60_ok"], d["v60_gen"])) for d in test], float)
    return run


# ---------- family C: margin-gated stop ----------
def gated(k):
    def sim_for(data, tau):
        out = []
        for d in data:
            p = next((p for p in d["points"] if p["name"] == f"a{k}"), None)
            out.append((p["stop_ok"], p["stop_gen"]) if p is not None and p["arch"][2] >= tau else (d["v60_ok"], d["v60_gen"]))
        return np.array(out, float)

    def run(train, test):
        margins = [p["arch"][2] for d in train for p in d["points"] if p["name"] == f"a{k}"]
        taus = [np.inf] + sorted(set(np.quantile(margins, np.linspace(0, 1, 41)))) if margins else [np.inf]
        best = None
        for tau in taus:
            s = sim_for(train, tau)
            if saving(s, train) >= 0.51 and (best is None or s[:, 0].sum() > best[1]):
                best = (tau, s[:, 0].sum())
        return sim_for(test, best[0] if best else np.inf)
    return run


# ---------- family D: VoC policies ----------
def feats(p, kind):
    return p["arch"] + (p["sig"] if kind == "signals" else [])


def fit_models(train, actions, kind, model):
    X, Y, C = [], {a: [] for a in actions}, {a: [] for a in actions}
    for d in train:
        for j, p in enumerate(d["points"]):
            X.append(feats(p, kind))
            for a in actions:
                y, g = outcome(d, j, a); Y[a].append(y); C[a].append(g - p["gen"])
    X = np.array(X, float)
    out = {}
    for a in actions:
        y, c = np.array(Y[a]), np.array(C[a], float)
        if model == "logreg":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        else:
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
            reg = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
        out[a] = (clf.fit(X, y) if 0 < y.mean() < 1 else float(y.mean()), reg.fit(X, c))
    return out


def precompute(data, models, kind):
    """Per question: arrays P[a], C[a] over its decision points."""
    pre = []
    for d in data:
        if not d["points"]:
            pre.append(None); continue
        X = np.array([feats(p, kind) for p in d["points"]], float)
        P = {a: (m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else np.full(len(X), m)) for a, (m, r) in models.items()}
        C = {a: np.maximum(r.predict(X), 0) for a, (m, r) in models.items()}
        pre.append((P, C))
    return pre


def run_policy(data, pre, actions, lam):
    res = []
    for d, pc in zip(data, pre):
        done = None
        if pc is not None:
            P, C = pc
            for j in range(len(d["points"])):
                val = {a: P[a][j] - lam * C[a][j] / 1024 for a in actions}
                best = max(val, key=val.get)
                if best in ("stop", "o70"):
                    done = outcome(d, j, best); break
        res.append(done if done is not None else (d["v60_ok"], d["v60_gen"]))
    return np.array(res, float)


def voc(actions, kind, model, target):
    def run(train, test):
        m = fit_models(train, actions, kind, model)
        ptr = precompute(train, m, kind)
        lam = next((l for l in LAMS if saving(run_policy(train, ptr, actions, l), train) >= target), LAMS[-1])
        return run_policy(test, precompute(test, m, kind), actions, lam)
    return run


def variants():
    v = {"v60_full": lambda tr, te: np.array([[d["v60_ok"], d["v60_gen"]] for d in te], float)}
    for k in (224, 320, 384, 448):
        v[f"B.fixed_a{k}"] = fixed(k)
    for k in (320, 384, 448):
        v[f"C.gated_a{k}"] = gated(k)
    for an, acts in ACTION_SETS.items():
        for kind in ("archived", "signals"):
            for model in ("logreg", "gbm"):
                for t in (0.51, 0.53):
                    v[f"D.{an}.{kind}.{model}.t{int(t * 100)}"] = voc(acts, kind, model, t)
    return v


def evaluate(fn, train_sets, test_sets):
    """Concatenate predictions for test sets (list of (train, test) pairs) in test order."""
    sims, rows = [], []
    for tr, te in zip(train_sets, test_sets):
        sims.append(fn(tr, te)); rows += te
    return rows, np.concatenate(sims)


def table(rows, sim):
    out = {}
    for panel in sorted({d["panel"] for d in rows}):
        for seed in sorted({d["seed"] for d in rows}):
            ix = [i for i, d in enumerate(rows) if d["panel"] == panel and d["seed"] == seed]
            out[f"{panel}/{seed}"] = summarise([rows[i] for i in ix], sim[ix])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v60", required=True); ap.add_argument("--o70", required=True)
    ap.add_argument("--cohorts", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reveal-holdout", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    data = build(a.v60, a.o70, a.cohorts)
    sel = [d for d in data if not holdout(d)]; hold = [d for d in data if holdout(d)]
    panels = sorted({d["panel"] for d in data})
    res = {"split": dict(selection=len(sel), holdout=len(hold)), "selection": {}, "holdout": {}}
    V = variants()
    for name, fn in V.items():
        if a.only and a.only not in name:
            continue
        trs, tes = [], []
        for panel in panels:  # fit per panel, 4-fold out-of-fold within the selection set
            P = [d for d in sel if d["panel"] == panel]
            for k in range(4):
                trs.append([d for d in P if cvfold(d) != k]); tes.append([d for d in P if cvfold(d) == k])
        rows, sim = evaluate(fn, trs, tes)
        t = table(rows, sim)
        res["selection"][name] = dict(cells=t, worst_pp=min(c["delta_pp"] for c in t.values()),
                                      mean_pp=round(float(np.mean([c["delta_pp"] for c in t.values()])), 2),
                                      min_save=min(c["saving_pct"] for c in t.values()),
                                      mean_save=round(float(np.mean([c["saving_pct"] for c in t.values()])), 2))
        r = res["selection"][name]
        print(f"{name:40s} worst {r['worst_pp']:+6.2f} mean {r['mean_pp']:+6.2f} minsave {r['min_save']:5.1f}", flush=True)
    elig = {n: r for n, r in res["selection"].items() if r["min_save"] >= GATE_SAVE}
    winner = max(elig, key=lambda n: (elig[n]["worst_pp"], elig[n]["mean_save"])) if elig else None
    res["winner"] = winner
    print("winner:", winner)
    if a.reveal_holdout and winner:
        for name in dict.fromkeys([winner, "v60_full"]):
            rows, sim = evaluate(V[name], [[d for d in sel if d["panel"] == p] for p in panels],
                                 [[d for d in hold if d["panel"] == p] for p in panels])
            t = table(rows, sim)
            res["holdout"][name] = dict(cells=t, passes=sum(c["delta_pp"] >= 0.10 and c["saving_pct"] >= 50 for c in t.values()))
            print("holdout", name, {k: (c["delta_pp"], c["ci95"], c["saving_pct"]) for k, c in t.items()})
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
