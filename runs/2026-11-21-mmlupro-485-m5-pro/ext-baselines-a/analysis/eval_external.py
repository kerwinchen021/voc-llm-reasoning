"""Offline replay of training-free external baselines on ext-baselines-A outputs (pre-registered rules:
see EXTERNAL_BASELINES_PLAN.md). Reference policy: Original70 on the same (question, seed) pairs.

Usage: python3 eval_external.py --ext OUT_DIR --o70 O70_DIR [O70_DIR ...] --json SCORES.json --md RESULTS.md
"""
import argparse
import glob
import hashlib
import json
import math
import random
from collections import Counter, defaultdict

PAPER_DEFAULTS = {"deer": "lam=0.95", "codestop": "thr=0.95,rmin=0.9,steps=1,delta=0.55,tau=9.5",
                  "dynasor": "I=64,k=3", "es_conv": "k=10"}
MIN_SAVE = 0.50
MIN_GAIN = 0.10  # percentage points, per seed and cohort (same gate as our own method)


def holdout(qid):
    return int(hashlib.sha256(("voc-matrix-holdout/" + qid).encode()).hexdigest(), 16) % 5 == 0


def load(ext_dir, o70_dirs):
    rows = {}
    for f in glob.glob(f"{ext_dir}/batches/*/*.json"):
        b = json.load(open(f))
        for r in b["arm"]["rows"]:
            r["panel"] = b["panel"]
            rows[(r["id"], r["seed"])] = r
    ref = {}
    for d in o70_dirs:
        for f in glob.glob(f"{d}/batches/*/*.json"):
            b = json.load(open(f))
            for r in b["arms"]["original70"]["rows"]:
                ref[(r["problem_id"], r["seed"])] = dict(correct=bool(r["correct"]), cost=r["full_generated_tokens"],
                                                         pred=r.get("prediction", (r.get("raw") or {}).get("prediction")), panel=b["panel"])
    keys = sorted(set(rows) & set(ref))
    return rows, ref, keys


def probe_map(r):
    return {p["t"]: p for p in r["probes"]}


def conf_geo(p):
    return math.exp(sum(p["lp"]) / len(p["lp"])) if p["lp"] else 0.0


def conf_mean(p):
    return sum(math.exp(x) for x in p["lp"]) / len(p["lp"]) if p["lp"] else 0.0


def stop_scan(r, seq, rule):
    """Walk probes at positions seq (ascending); rule(i, probe, history) -> True to stop.
    Returns (correct, cost, stop_t). Without a stop, answer with the probe at the end of thinking."""
    pm = probe_map(r)
    end = r["thought_len"]
    spent, hist = 0, []
    for t in seq:
        p = pm[t]
        spent += p["n"]
        hist.append((t, p))
        if rule(len(hist) - 1, p, hist):
            return p["correct"], t + spent, t
    p = pm[end]
    return p["correct"], end + spent + p["n"], end


def think_cost(r):
    return r["think_tokens"]


# ---- methods: name -> {config: fn(row) -> (correct, cost)} --------------------------------------
def methods():
    M = defaultdict(dict)
    M["native_full"]["-"] = lambda r: (r["full"]["correct"], think_cost(r) + r["full"]["n"])
    M["native_short"]["-"] = lambda r: (probe_map(r)[r["thought_len"]]["correct"],
                                        r["thought_len"] + probe_map(r)[r["thought_len"]]["n"])
    for B in range(64, 1024, 64):
        def bf(r, B=B):
            t = B if B < r["thought_len"] else r["thought_len"]
            p = probe_map(r)[t]
            return p["correct"], t + p["n"]
        M["s1_budget"][f"B={B}"] = bf
    for lam in (0.80, 0.85, 0.90, 0.95, 0.97, 0.99):
        M["deer"][f"lam={lam}"] = lambda r, lam=lam: stop_scan(
            r, r["wait"], lambda i, p, h: p["pred"] is not None and conf_geo(p) >= lam)[:2]
    for thr in (0.9, 0.95, 0.99):
        for delta in (0.4, 0.55, 0.7):
            for tau in (3.0, 6.0, 9.5):
                def code(r, thr=thr, delta=delta, tau=tau, rmin=0.9, steps=1):
                    def rule(i, p, h):
                        rk = max(rmin, thr - (thr - rmin) * i / steps)
                        c = conf_mean(p)
                        tk = h[-1][0]
                        D = sum(math.log(tk / ti) + 1 for ti, pi in h if conf_mean(pi) < delta)
                        return (p["pred"] is not None and c >= rk) or D >= tau
                    return stop_scan(r, r["wait"], rule)[:2]
                M["codestop"][f"thr={thr},rmin=0.9,steps=1,delta={delta},tau={tau}"] = code
    for I in (64, 128, 192, 256):
        for k in (2, 3, 4):
            def dyn(r, I=I, k=k):
                seq = [t for t in r["grid"] if t % I == 0]
                return stop_scan(r, seq, lambda i, p, h: len(h) >= k and p["pred"] is not None and
                                 len({q["pred"] for _, q in h[-k:]}) == 1)[:2]
            M["dynasor"][f"I={I},k={k}"] = dyn
    for k in (2, 3, 5, 10):
        M["es_conv"][f"k={k}"] = lambda r, k=k: stop_scan(
            r, r["par"], lambda i, p, h: len(h) >= k and p["pred"] is not None and
            len({q["pred"] for _, q in h[-k:]}) == 1)[:2]
    for th in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        M["halt_entropy"][f"theta={th}"] = lambda r, th=th: stop_scan(
            r, r["par"], lambda i, p, h: p["pred"] is not None and p["ent0"] is not None and p["ent0"] < th)[:2]
    M["nothinking"]["-"] = lambda r: (r["nothink"]["correct"], r["nothink"]["n"])
    return M


def vote(preds):
    c = Counter(x for x in preds if x is not None)
    return c.most_common(1)[0][0] if c else None


def group_methods(rows, ref, keys):
    """Question-level methods that pool the 4 seeds (cost = sum over seeds), repeated per (id, seed)."""
    by_q = defaultdict(list)
    for k in keys:
        by_q[k[0]].append(k)
    out = {"nothinking_vote4": {}, "original70_sc4": {}, "native_sc4": {}, "esc_w2": {}}
    for q, ks in by_q.items():
        if len(ks) < 4:
            continue
        rs = [rows[k] for k in ks]
        v = vote([r["nothink"]["pred"] for r in rs])
        okv = any(r["nothink"]["pred"] == v and r["nothink"]["correct"] for r in rs) if v else False
        cv = sum(r["nothink"]["n"] for r in rs)
        v2 = vote([ref[k]["pred"] for k in ks])
        ok2 = any(ref[k]["pred"] == v2 and ref[k]["correct"] for k in ks) if v2 else False
        c2 = sum(ref[k]["cost"] for k in ks)
        # self-consistency over the 4 native-full samples (seed order fixed), and ESC (Li+ 2024):
        # draw samples in seed order in windows of w=2, stop when a window is unanimous.
        ks_sorted = sorted(ks, key=lambda k: k[1])
        fs = [rows[k]["full"] for k in ks_sorted]
        costs = [think_cost(rows[k]) + rows[k]["full"]["n"] for k in ks_sorted]
        v3 = vote([f["pred"] for f in fs])
        ok3 = any(f["pred"] == v3 and f["correct"] for f in fs) if v3 else False
        used = 4
        for w0 in range(0, 4, 2):
            win = [f["pred"] for f in fs[w0:w0 + 2]]
            if win[0] is not None and len(set(win)) == 1:
                used = w0 + 2
                break
        v4 = vote([f["pred"] for f in fs[:used]])
        ok4 = any(f["pred"] == v4 and f["correct"] for f in fs[:used]) if v4 else False
        for k in ks:
            out["native_sc4"][k] = (ok3, sum(costs))
            out["esc_w2"][k] = (ok4, sum(costs[:used]))
            out["nothinking_vote4"][k] = (okv, cv)
            out["original70_sc4"][k] = (ok2, c2)
    return out


def summarize(res, ref, keys, B=2000, seed=0):
    ks = [k for k in keys if k in res]
    if not ks:
        return None
    acc = sum(res[k][0] for k in ks) / len(ks)
    acc0 = sum(ref[k]["correct"] for k in ks) / len(ks)
    cost = sum(res[k][1] for k in ks) / len(ks)
    cost0 = sum(ref[k]["cost"] for k in ks) / len(ks)
    by_q = defaultdict(list)
    for k in ks:
        by_q[k[0]].append(res[k][0] - ref[k]["correct"])
    qs = list(by_q)
    rng = random.Random(seed)
    boots = []
    for _ in range(B):
        s = n = 0
        for q in (rng.choice(qs) for _ in qs):
            s += sum(by_q[q]); n += len(by_q[q])
        boots.append(100 * s / n)
    boots.sort()
    return dict(n=len(ks), acc=100 * acc, acc_o70=100 * acc0, delta=100 * (acc - acc0),
                ci=[boots[int(0.025 * B)], boots[int(0.975 * B) - 1]], cost=cost, cost_o70=cost0,
                save=1 - cost / cost0)


def gate(res, ref, keys):
    cells = {}
    for panel in ("mmlupro477", "tabmwp623"):
        for seed in sorted({k[1] for k in keys}):
            ks = [k for k in keys if ref[k]["panel"] == panel and k[1] == seed]
            s = summarize(res, ref, ks, B=200)
            if s:
                cells[f"{panel}/{seed}"] = dict(delta=s["delta"], save=s["save"], ci=s["ci"],
                                                ok=s["delta"] >= MIN_GAIN and s["save"] >= MIN_SAVE)
    return dict(cells=cells, passed=sum(c["ok"] for c in cells.values()), total=len(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext", required=True); ap.add_argument("--o70", nargs="+", required=True)
    ap.add_argument("--json", required=True); ap.add_argument("--md", required=True)
    a = ap.parse_args()
    rows, ref, keys = load(a.ext, a.o70)
    sel = [k for k in keys if not holdout(k[0])]
    hold = [k for k in keys if holdout(k[0])]
    results = {}
    table = {}
    for fam, cfgs in methods().items():
        for cfg, fn in cfgs.items():
            table[(fam, cfg)] = {k: fn(rows[k]) for k in keys}
    for fam, d in group_methods(rows, ref, keys).items():
        table[(fam, "-")] = d
    for (fam, cfg), res in table.items():
        e = results.setdefault(fam, {})
        e[cfg] = dict(selection=summarize(res, ref, sel, B=300), holdout=summarize(res, ref, hold, B=300))
    # pre-registered choices
    chosen = {}
    for fam, cfgs in results.items():
        pick = {}
        if fam in PAPER_DEFAULTS:
            pick["paper_default"] = PAPER_DEFAULTS[fam]
        cfgs = {c: v for c, v in cfgs.items() if v["selection"]}
        if not cfgs:
            continue
        ok = [(v["selection"]["acc"], v["selection"]["save"], c) for c, v in cfgs.items()
              if v["selection"] and v["selection"]["save"] >= MIN_SAVE]
        if len(cfgs) == 1:
            pick["only"] = next(iter(cfgs))
        elif ok:
            pick["tuned"] = max(ok)[2]
        elif len(cfgs) > 1:
            pick["tuned_no_saving"] = max((v["selection"]["acc"], v["selection"]["save"], c)
                                          for c, v in cfgs.items())[2]
        chosen[fam] = pick
    final = {}
    for fam, pick in chosen.items():
        for role, cfg in pick.items():
            res = table[(fam, cfg)]
            final[f"{fam}[{role}]"] = dict(family=fam, config=cfg, role=role,
                                          all=summarize(res, ref, keys), holdout=summarize(res, ref, hold),
                                          by_panel={p: summarize(res, ref, [k for k in keys if ref[k]["panel"] == p])
                                                    for p in ("mmlupro477", "tabmwp623")},
                                          gate=gate(res, ref, keys))
    json.dump(dict(n_pairs=len(keys), n_selection=len(sel), n_holdout=len(hold), grid=results, final=final),
              open(a.json, "w"), indent=1)
    L = ["# External training-free baselines (ext-baselines-A, dev cohorts)", "",
         f"Pairs (question, seed): {len(keys)}; selection {len(sel)}, hold-out {len(hold)}. "
         "Δ = accuracy minus Original70 on the same pairs (pp), 95% paired bootstrap CI over questions. "
         "Save = 1 − generated tokens / Original70 generated tokens.", "",
         "| method | config | role | acc (all) | Δ vs O70 [CI] | save | hold-out Δ | hold-out save | gate cells |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, f in sorted(((n, f) for n, f in final.items() if f["all"]), key=lambda kv: -kv[1]["all"]["acc"]):
        s, g = f["all"], f["gate"]
        h = f["holdout"] or dict(delta=float("nan"), save=float("nan"))
        L.append(f"| {f['family']} | {f['config']} | {f['role']} | {s['acc']:.2f} | {s['delta']:+.2f} "
                 f"[{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] | {100*s['save']:.1f}% | {h['delta']:+.2f} | "
                 f"{100*h['save']:.1f}% | {g['passed']}/{g['total']} |")
    open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
