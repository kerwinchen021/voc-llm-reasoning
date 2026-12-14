"""Learn the value of continuing from recorded confidence signals and compare frontiers.

Input: results/out/batches/<panel>/<nnn>-<seed>.json from run_signal_acquisition.py, plus the
two cohorts (for gold answers). Output: SIGNAL_ANALYSIS.json next to the results.

Decision points along each Original70 trajectory:
  state   after the 256-token prefix (generated = 256)
  a<k>    after k final-answer tokens, k in the recorded checkpoints
At a point the policy either STOPs (answer = arg-max option read-out, generated so far plus the
chosen option's tokens; read-out prefill is charged to submitted input) or CONTINUEs along the
recorded trajectory. Reaching the end returns Original70's own graded answer and bill.

Two feature sets are compared at equal cost:
  archived  position, segment, read-out margin/max-prob/stability (what earlier archives had)
  signals   archived + per-token log-prob / entropy / top-2 gap summaries up to the point
The VoC rule stops at the first point where  P(correct|stop) - P(correct|end) >= -lam * rem/1024,
with both probabilities from cross-fitted logistic models and rem the remaining recorded tokens'
expected value. lam sweeps the frontier; the operating point is chosen on training data only.
"""
from fractions import Fraction
import glob
import json
import math
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OPTION_TOKENS = 4          # charge for emitting the chosen option when stopping early
TARGET_SAVING = 0.55       # design point: 5 points of margin over the 50 % gate


def frac(s):
    try:
        s = s.replace(",", "").strip()
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(a) / Fraction(b)
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def window(seq, end, width):
    part = seq[max(0, end - width):end]
    return part if part else [0.0]


def token_features(sig, prefix_len, cont_len, t):
    """Summaries of all tokens generated up to absolute position t (prefix, continuation, answer)."""
    lp, ent, gap = [], [], []
    for name in ("prefix", "continuation", "answer"):
        s = sig.get(name)
        if s:
            lp += s["lp"]; ent += s["ent"]; gap += s["gap"]
    t = min(t, len(lp))
    out = []
    for w in (32, 128):
        l, e, g = window(lp, t, w), window(ent, t, w), window(gap, t, w)
        out += [np.mean(l), np.min(l), np.mean(e), np.mean(np.array(e) > 1.0), np.mean(g)]
    out += [np.mean(lp[:t]) if t else 0.0, np.mean(ent[:t]) if t else 0.0]
    return out


def readout_features(scores, prev_choice):
    s = np.asarray(scores, float)
    p = np.exp(s - s.max()); p /= p.sum()
    order = np.argsort(-s)
    choice = int(order[0])
    margin = float(s[order[0]] - s[order[1]])
    ent = float(-(p * np.log(p + 1e-12)).sum())
    return choice, [margin, float(p.max()), ent, float(choice == prev_choice)]


def trajectories(results, cohorts):
    gold = {}
    for c in cohorts:
        for line in open(c):
            q = json.loads(line)
            gold[q["id"]] = q["answer"]
    out = []
    for f in sorted(glob.glob(str(Path(results) / "out" / "batches" / "*" / "*.json"))):
        b = json.load(open(f))
        panel, seed = b["panel"], b["seed"]
        for row in b["arms"]["original70"]["rows"]:
            pid = row["problem_id"]
            sig, rd = b["signals"][pid], b["readouts"][pid]
            opts = [frac(o) for o in rd["options"]]
            g = frac(gold[pid])
            truth = next((i for i, o in enumerate(opts) if o is not None and g is not None and o == g), None)
            raw, st = row["raw"], row["original_state"]
            P, C, A = len(st["reasoning"]), len(raw["continuation"]["token_ids"]) if raw.get("continuation") else 0, len(raw["answer"]["token_ids"])
            total = int(row["output_tokens"])
            final_ok = int(row["correct"] in (True, 1, "True"))
            pts, prev = [], None
            seq = [("state", P, rd["state256"])] + [(f"a{k}", P + C + int(k), s) for k, s in sorted(rd["answer"].items(), key=lambda kv: int(kv[0]))]
            for name, t, scores in seq:
                if t >= total:
                    continue
                choice, rf = readout_features(scores, prev)
                prev = choice
                pts.append(dict(name=name, t=t, stop_ok=int(choice == truth), stop_gen=t + OPTION_TOKENS,
                                arch=[t / 1024, float(name == "state"), float(raw["action"] == "STOP"), *rf],
                                sig=token_features(sig, P, C, t)))
            out.append(dict(panel=panel, seed=seed, id=pid, final_ok=final_ok, total=total,
                            action=raw["action"], points=pts))
    return out


def design(trajs, kind):
    X, y_stop, y_end, rem, owner = [], [], [], [], []
    for j, tr in enumerate(trajs):
        for p in tr["points"]:
            feats = p["arch"] + (p["sig"] if kind in ("signals", "twohead") else [])
            X.append(feats); y_stop.append(p["stop_ok"]); y_end.append(tr["final_ok"])
            rem.append(tr["total"] - p["stop_gen"]); owner.append(j)
    return np.array(X, float), np.array(y_stop), np.array(y_end), np.array(rem, float), np.array(owner)


N_ARCH = 7  # length of p["arch"]


class StopHead:
    """Stop-correctness head restricted to the read-out / position features (first N_ARCH columns)."""
    def __init__(self, model): self.model = model
    def fit(self, X, y): self.model.fit(X[:, :N_ARCH], y); return self
    def predict_proba(self, X): return self.model.predict_proba(X[:, :N_ARCH])


def fit(X, ys, ye, rem, twohead=False):
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    m_stop = StopHead(clf()).fit(X, ys) if twohead else clf().fit(X, ys)
    m_end = clf().fit(X, ye)
    m_rem = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, rem)
    return m_stop, m_end, m_rem


def gain(models, X):
    m_stop, m_end, m_rem = models
    return m_stop.predict_proba(X)[:, 1] - m_end.predict_proba(X)[:, 1], np.maximum(m_rem.predict(X), 1.0)


def simulate(trajs, idx_points, g, r, lam):
    """Run the stopping rule; returns per-trajectory (correct, generated)."""
    res = []
    for j, tr in enumerate(trajs):
        ok, gen = tr["final_ok"], tr["total"]
        for p, k in zip(tr["points"], idx_points[j]):
            if g[k] >= -lam * r[k] / 1024:
                ok, gen = p["stop_ok"], p["stop_gen"]
                break
        res.append((ok, gen))
    return np.array(res, float)


def simulate_random(trajs, q, rng):
    """Stop at each decision point independently with probability q (no information used)."""
    res = []
    for tr in trajs:
        ok, gen = tr["final_ok"], tr["total"]
        for p in tr["points"]:
            if rng.random() < q:
                ok, gen = p["stop_ok"], p["stop_gen"]
                break
        res.append((ok, gen))
    return np.array(res, float)


def matched_random(test, target_gen, reps=200, seed=20261123):
    """Expected accuracy of uninformed random stopping at the same total generation as a policy."""
    rng = np.random.default_rng(seed)
    lo, hi = 0.0, 1.0
    for _ in range(30):
        q = (lo + hi) / 2
        g = np.mean([simulate_random(test, q, rng)[:, 1].sum() for _ in range(20)])
        lo, hi = (q, hi) if g > target_gen else (lo, q)
    sims = [simulate_random(test, q, rng) for _ in range(reps)]
    return q, np.mean(sims, axis=0)


def simulate_boundary(trajs, idx_points, g, r, lam, width, rng):
    """Deterministic VoC rule, except within +/-width of the threshold stop with a linear ramp
    probability (the randomized threshold that meets a budget constraint exactly)."""
    res = []
    for j, tr in enumerate(trajs):
        ok, gen = tr["final_ok"], tr["total"]
        for p, k in zip(tr["points"], idx_points[j]):
            margin = g[k] + lam * r[k] / 1024
            prob = 1.0 if margin >= width else 0.0 if margin <= -width else (margin + width) / (2 * width)
            if rng.random() < prob:
                ok, gen = p["stop_ok"], p["stop_gen"]
                break
        res.append((ok, gen))
    return np.array(res, float)


def point_index(trajs):
    idx, k = [], 0
    for tr in trajs:
        idx.append(list(range(k, k + len(tr["points"])))); k += len(tr["points"])
    return idx


def frontier(train, test, kind, lams):
    Xtr, ys, ye, rem, _ = design(train, kind)
    models = fit(Xtr, ys, ye, rem, twohead=(kind == "twohead"))
    Xte, *_ = design(test, kind)
    g, r = gain(models, Xte)
    gtr, rtr = gain(models, Xtr)
    itr, ite = point_index(train), point_index(test)
    base_tr = np.array([[t["final_ok"], t["total"]] for t in train], float).sum(0)
    # operating point chosen on training data: largest accuracy with saving >= target
    best = None
    for lam in lams:
        s = simulate(train, itr, gtr, rtr, lam).sum(0)
        if 1 - s[1] / base_tr[1] >= TARGET_SAVING and (best is None or s[0] > best[1]):
            best = (lam, s[0])
    curve = []
    for lam in lams:
        curve.append((lam, simulate(test, ite, g, r, lam)))
    extra = dict(ite=ite, g=g, r=r)
    return curve, (best[0] if best else None), extra


def report(test, sim):
    out = {}
    for seed in sorted({t["seed"] for t in test}):
        ix = [i for i, t in enumerate(test) if t["seed"] == seed]
        base = np.array([[test[i]["final_ok"], test[i]["total"]] for i in ix], float)
        pol = sim[ix]
        d = pol[:, 0] - base[:, 0]
        rng = np.random.default_rng(20261123)
        boot = rng.integers(len(ix), size=(4000, len(ix)))
        ci = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
        out[str(seed)] = dict(n=len(ix), correct=int(pol[:, 0].sum()), original_correct=int(base[:, 0].sum()),
                              delta_pp=float(d.mean() * 100), delta_ci95_pp=[float(ci[0]), float(ci[1])],
                              generated_saving_pct=float(100 * (1 - pol[:, 1].sum() / base[:, 1].sum())))
    return out


def main(results, cohorts):
    trajs = trajectories(results, cohorts)
    panels = sorted({t["panel"] for t in trajs})
    lams = [0.0] + list(np.geomspace(1e-4, 20, 60))
    out = dict(trajectories=len(trajs), panels={p: sum(t["panel"] == p for t in trajs) for p in panels}, transfer={})
    for train_p in panels:
        for test_p in panels:
            if train_p == test_p:
                continue
            train = [t for t in trajs if t["panel"] == train_p]
            test = [t for t in trajs if t["panel"] == test_p]
            block = {}
            for kind in ("archived", "signals"):
                curve, lam, extra = frontier(train, test, kind, lams)
                pts = []
                for l, sim in curve:
                    rep = report(test, sim)
                    pts.append(dict(lam=float(l), by_seed=rep))
                chosen = next((p for p in pts if lam is not None and abs(p["lam"] - lam) < 1e-12), None)
                stochastic = None
                if lam is not None:
                    det = dict(curve)[lam]
                    q, rand = matched_random(test, det[:, 1].sum())
                    rng = np.random.default_rng(7)
                    width = float(np.std(extra["g"]) * 0.25)
                    bnd = np.mean([simulate_boundary(test, extra["ite"], extra["g"], extra["r"], lam, width, rng)
                                   for _ in range(200)], axis=0)
                    stochastic = dict(matched_random_q=q, matched_random=report(test, rand),
                                      boundary_width=width, boundary_randomized=report(test, bnd))
                block[kind] = dict(chosen_lambda=lam, operating_point=chosen, stochastic=stochastic, frontier=pts)
            out["transfer"][f"{train_p}->{test_p}"] = block
    Path(results, "SIGNAL_ANALYSIS.json").write_text(json.dumps(out, indent=1))
    for k, v in out["transfer"].items():
        for kind in ("archived", "signals"):
            op = v[kind]["operating_point"]
            fmt = lambda rep: {s: (round(r["delta_pp"], 2), round(r["generated_saving_pct"], 1)) for s, r in (rep or {}).items()}
            st = v[kind]["stochastic"] or {}
            print(k, kind, "VoC", fmt((op or {}).get("by_seed")), "| random@same-cost", fmt(st.get("matched_random")),
                  "| boundary-randomized", fmt(st.get("boundary_randomized")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
