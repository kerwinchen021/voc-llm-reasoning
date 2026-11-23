"""Pre-registered analysis for v60-signal (development data only).

Inputs
  --v60  results/out of v60-signal       (arms.v60_512, signals, readouts with state64/answer k)
  --o70  results/out of signal-acquisition (arms.original70, signals, readouts)
  cohort files (gold answers)
Merged on (question id, seed).

Sequential policy along the v60 stream. At each v60 decision point (state64, answer checkpoint k):
  STOP     answer = arg-max option read-out now; generated = 64 + k + OPTION_TOKENS
  CONTINUE keep generating the v60 stream (to the next checkpoint; after the last one, the full v60
           arm with its own repair/late choice: correct and bill as recorded)
  SWITCH   abandon v60 (its tokens stay charged) and run Original70; outcome and bill of the recorded
           Original70 trajectory for the same question and seed are added
Value of each action = P(correct | features) - lam * expected additional generated tokens / 1024, with
P from cross-fitted logistic models and costs from ridge models (STOP's cost is known exactly).
lam is chosen on training folds for TARGET saving vs Original70, or set online per batch of 8.

Comparators at matched generation: fixed caps (STOP at checkpoint k for every question), full v60,
Original70, the same policy with read-out/position features only ("archived"), and an uninformed
random policy that mixes the same actions with probabilities tuned to the same cost.
Report per panel and seed: accuracy delta (pp, paired bootstrap 95% CI) and generation saving.
"""
from fractions import Fraction
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OPTION_TOKENS = 4
PREFIX = 64
TARGET = 0.55


def frac(s):
    try:
        s = s.replace(",", "").strip()
        if "/" in s:
            a, b = s.split("/", 1)
            return Fraction(a) / Fraction(b)
        return Fraction(s)
    except (ValueError, ZeroDivisionError, AttributeError):
        return None


def truth_index(options, gold):
    g = frac(gold)
    for i, o in enumerate(options):
        v = frac(o)
        if v is not None and g is not None and v == g:
            return i
    return None


def ro_feats(scores, prev):
    s = np.asarray(scores, float)
    p = np.exp(s - s.max()); p /= p.sum()
    o = np.argsort(-s)
    return int(o[0]), [float(s[o[0]] - s[o[1]]), float(p.max()), float(-(p * np.log(p + 1e-12)).sum()), float(o[0] == prev)]


def tok_feats(segs, t):
    lp, ent, gap = [], [], []
    for name in ("prefix", "answer"):
        s = segs.get(name)
        if s:
            lp += s["lp"]; ent += s["ent"]; gap += s["gap"]
    t = max(1, min(t, len(lp))) if lp else 1
    if not lp:
        return [0.0] * 8
    w = lambda x, n: np.array(x[max(0, t - n):t] or [0.0])
    return [w(lp, 32).mean(), w(ent, 32).mean(), w(ent, 128).mean(), (w(ent, 128) > 1).mean(),
            w(gap, 128).mean(), np.mean(lp[:t]), np.mean(ent[:t]), w(lp, 128).min()]


def load(out_dir, arm):
    rows = {}
    for f in sorted(glob.glob(str(Path(out_dir) / "batches" / "*" / "*.json"))):
        b = json.load(open(f))
        for r in b["arms"][arm]["rows"]:
            pid = r.get("problem_id", r.get("id"))
            rows[(pid, int(b["seed"]))] = dict(panel=b["panel"], row=r, sig=b["signals"].get(pid, {}),
                                              ro=b["readouts"].get(pid, {}))
    return rows


def ok(v):
    return int(v in (True, 1, "True", "1"))


def build(v60_dir, o70_dir, cohorts):
    gold = {json.loads(l)["id"]: json.loads(l)["answer"] for c in cohorts for l in open(c)}
    V, O = load(v60_dir, "v60_512"), load(o70_dir, "original70")
    data = []
    for key, v in V.items():
        if key not in O:
            continue
        o = O[key]
        ro = v["ro"]; opts = ro.get("options") or []
        ti = truth_index(opts, gold[key[0]])
        pts, prev = [], None
        seq = ([("state64", 0, ro["state64"])] if ro.get("state64") else []) + \
              [(f"a{k}", int(k), s) for k, s in sorted(ro.get("answer", {}).items(), key=lambda x: int(x[0]))]
        v_total = int(v["row"]["output_tokens"])
        for name, k, scores in seq:
            gen_now = PREFIX + k
            if gen_now + OPTION_TOKENS >= v_total:
                break
            choice, rf = ro_feats(scores, prev); prev = choice
            arch = [k / 512, float(name == "state64"), *rf]
            pts.append(dict(name=name, gen=gen_now, stop_ok=int(choice == ti), stop_gen=gen_now + OPTION_TOKENS,
                            arch=arch, sig=tok_feats(v["sig"], gen_now)))
        data.append(dict(id=key[0], seed=key[1], panel=v["panel"], v60_ok=ok(v["row"]["correct"]), v60_gen=v_total,
                         o70_ok=ok(o["row"]["correct"]), o70_gen=int(o["row"]["output_tokens"]), points=pts))
    return data


ACTIONS = ("stop", "v60", "o70")


def outcome(d, j, a):
    """Correct and total generation if action a is taken at point j."""
    p = d["points"][j]
    if a == "stop":
        return p["stop_ok"], p["stop_gen"]
    if a == "o70":
        return d["o70_ok"], p["gen"] + d["o70_gen"]
    return d["v60_ok"], d["v60_gen"]


def design(data, kind):
    X, Y, C = [], {a: [] for a in ACTIONS}, {a: [] for a in ACTIONS}
    for d in data:
        for j, p in enumerate(d["points"]):
            X.append(p["arch"] + (p["sig"] if kind == "signals" else []))
            for a in ACTIONS:
                y, g = outcome(d, j, a)
                Y[a].append(y); C[a].append(g - p["gen"])
    return np.array(X, float), {a: np.array(v) for a, v in Y.items()}, {a: np.array(v, float) for a, v in C.items()}


def fit(data, kind):
    X, Y, C = design(data, kind)
    clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    reg = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    models = {}
    for a in ACTIONS:
        y = Y[a]
        models[a] = (clf().fit(X, y) if 0 < y.mean() < 1 else y.mean(), reg().fit(X, C[a]))
    return models


def values(models, X):
    P, Cst = {}, {}
    for a, (m, r) in models.items():
        P[a] = m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else np.full(len(X), m)
        Cst[a] = np.maximum(r.predict(X), 0)
    return P, Cst


def policy(data, models, kind, lam, online=False, eta=0.8, batch=8):
    res, spent, ref = [], 0.0, 0.0
    for b in range(0, len(data), batch):
        for d in data[b:b + batch]:
            done = None
            if d["points"]:
                X = np.array([p["arch"] + (p["sig"] if kind == "signals" else []) for p in d["points"]], float)
                P, Cst = values(models, X)
                for j in range(len(d["points"])):
                    val = {a: P[a][j] - lam * Cst[a][j] / 1024 for a in ACTIONS}
                    best = max(val, key=val.get)
                    if best in ("stop", "o70"):
                        done = outcome(d, j, best); break
            if done is None:
                done = (d["v60_ok"], d["v60_gen"])
            res.append(done); spent += done[1]; ref += d["o70_gen"]
        if online:
            lam = float(np.clip(lam * np.exp(eta * ((spent / max(ref, 1)) - (1 - TARGET)) / (1 - TARGET)), 1e-5, 50))
    return np.array(res, float), lam


def random_policy(data, probs, rng):
    res = []
    for d in data:
        a = rng.choice(len(probs), p=probs)
        if a == 0 and d["points"]:
            j = rng.integers(len(d["points"])); res.append(outcome(d, j, "stop"))
        elif a == 2:
            res.append((d["o70_ok"], PREFIX + d["o70_gen"]))
        else:
            res.append((d["v60_ok"], d["v60_gen"]))
    return np.array(res, float)


def matched_random(data, gen_target, rng):
    best = None
    for p_stop in np.linspace(0, 1, 21):
        for p_o70 in np.linspace(0, 1 - p_stop, 11):
            probs = np.array([p_stop, 1 - p_stop - p_o70, p_o70])
            sims = np.mean([random_policy(data, probs, rng) for _ in range(30)], axis=0)
            gap = abs(sims[:, 1].sum() - gen_target)
            if best is None or gap < best[0] or (abs(gap - best[0]) < 1e-9 and sims[:, 0].sum() > best[1][:, 0].sum()):
                best = (gap, sims)
    return best[1]


def summarise(data, sim):
    base = np.array([[d["o70_ok"], d["o70_gen"]] for d in data], float)
    diff = sim[:, 0] - base[:, 0]
    rng = np.random.default_rng(20261123)
    boot = rng.integers(len(data), size=(4000, len(data)))
    ci = np.percentile(diff[boot].mean(1) * 100, [2.5, 97.5])
    return dict(n=len(data), delta_pp=round(float(diff.mean() * 100), 2), ci95=[round(float(x), 2) for x in ci],
                saving_pct=round(float(100 * (1 - sim[:, 1].sum() / base[:, 1].sum())), 2))


def main():
    global TARGET
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v60", required=True); ap.add_argument("--o70", required=True)
    ap.add_argument("--cohorts", nargs="+", required=True); ap.add_argument("--out", default="V60_SIGNAL_ANALYSIS.json"); ap.add_argument("--target", type=float, default=0.55)
    a = ap.parse_args()
    TARGET = a.target
    data = build(a.v60, a.o70, a.cohorts)
    fold = lambda d: int(hashlib.sha256(("v60cv/" + d["id"]).encode()).hexdigest(), 16) % 5
    lams = [0.0] + list(np.geomspace(1e-3, 20, 40))
    report = {}
    for panel in sorted({d["panel"] for d in data}):
        P = [d for d in data if d["panel"] == panel]
        out = {kind: [None] * len(P) for kind in ("archived", "signals", "signals_online")}
        for k in range(5):
            tr = [d for d in P if fold(d) != k]; te_i = [i for i, d in enumerate(P) if fold(d) == k]; te = [P[i] for i in te_i]
            base_tr = sum(d["o70_gen"] for d in tr)
            for kind in ("archived", "signals"):
                m = fit(tr, kind)
                lam = next((l for l in lams if 1 - policy(tr, m, kind, l)[0][:, 1].sum() / base_tr >= TARGET), lams[-1])
                sim, _ = policy(te, m, kind, lam)
                for j, i in enumerate(te_i): out[kind][i] = sim[j]
                if kind == "signals":
                    sim, _ = policy(te, m, kind, lam, online=True)
                    for j, i in enumerate(te_i): out["signals_online"][i] = sim[j]
        rep = {}
        for seed in sorted({d["seed"] for d in P}):
            ix = [i for i, d in enumerate(P) if d["seed"] == seed]; S = [P[i] for i in ix]
            r = {kind: summarise(S, np.array([out[kind][i] for i in ix])) for kind in out}
            r["v60_full"] = summarise(S, np.array([[d["v60_ok"], d["v60_gen"]] for d in S], float))
            caps = sorted({p["name"] for d in S for p in d["points"]})
            for c in caps:
                r[f"fixed_{c}"] = summarise(S, np.array([next(((p["stop_ok"], p["stop_gen"]) for p in d["points"] if p["name"] == c),
                                                                 (d["v60_ok"], d["v60_gen"])) for d in S], float))
            sig = np.array([out["signals"][i] for i in ix])
            r["random_matched_to_signals"] = summarise(S, matched_random(S, sig[:, 1].sum(), np.random.default_rng(seed)))
            r["passes_gate_signals"] = bool(r["signals"]["delta_pp"] >= 0.10 and r["signals"]["saving_pct"] >= 50)
            rep[str(seed)] = r
        report[panel] = rep
    Path(a.out).write_text(json.dumps(report, indent=1))
    for panel, rep in report.items():
        for seed, r in rep.items():
            print(panel, seed, {k: (v["delta_pp"], v["saving_pct"]) for k, v in r.items() if isinstance(v, dict) and k in
                                ("archived", "signals", "signals_online", "v60_full", "random_matched_to_signals")},
                  "pass" if r["passes_gate_signals"] else "no-pass")


if __name__ == "__main__":
    main()
