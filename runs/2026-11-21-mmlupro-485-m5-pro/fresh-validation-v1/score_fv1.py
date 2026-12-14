"""Score fresh-validation-v1 against its pre-registered gate (PREREGISTRATION.md).

Per (set, seed) cell: Δaccuracy(p64_c512 − Original70) ≥ +0.10 pp AND generated-token saving ≥ 50 %.
Paired by (question, seed); 95 % paired bootstrap CIs (question resampling, 10,000 draws, seed 20261127).
Inputs: o70/results/out and v60/results/out (fetched by the scheduler)."""
import glob, json, random, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent

def load(pattern, arm):
    out = {}
    for f in glob.glob(str(HERE / pattern)):
        b = json.load(open(f))
        rows = b["arms"]["original70"]["rows"] if arm == "o70" else b["arm"]["rows"]
        for r in rows:
            qid = r.get("problem_id") or r["id"]
            cost = r["full_generated_tokens"] if arm == "o70" else r["output_tokens"]
            out[(b["panel"], qid, r["seed"])] = (bool(r["correct"]), float(cost))
    return out

def boot(pairs, B=10000, seed=20261127):
    by_q = defaultdict(list)
    for (q, _), v in pairs.items(): by_q[q].append(v)
    qs = list(by_q); rng = random.Random(seed); ds, ss = [], []
    for _ in range(B):
        a = b = ca = cb = n = 0
        for q in (rng.choice(qs) for _ in qs):
            for (x, cx), (y, cy) in by_q[q]: a += x; b += y; ca += cx; cb += cy; n += 1
        ds.append(100 * (a - b) / n); ss.append(100 * (1 - ca / cb))
    ds.sort(); ss.sort(); k = int(.025 * B)
    return (ds[k], ds[-k - 1]), (ss[k], ss[-k - 1])

def main():
    O = load("o70/results/out/batches/*/*.json", "o70"); V = load("v60/results/out/batches/p64_c512/*/*.json", "v60")
    keys = sorted(set(O) & set(V)); cells = defaultdict(dict)
    for k in keys: cells[(k[0], k[2])][(k[1], k[2])] = (V[k], O[k])
    report = dict(n_pairs=len(keys), missing_v60=len(set(O) - set(V)), missing_o70=len(set(V) - set(O)), cells={})
    for (panel, seed), pairs in sorted(cells.items()):
        n = len(pairs); acc_v = sum(v[0][0] for v in pairs.values()); acc_o = sum(v[1][0] for v in pairs.values())
        tok_v = sum(v[0][1] for v in pairs.values()); tok_o = sum(v[1][1] for v in pairs.values())
        d = 100 * (acc_v - acc_o) / n; sv = 100 * (1 - tok_v / tok_o)
        (dl, dh), (sl, sh) = boot({k: ((a[0], a[1]), (b[0], b[1])) for k, (a, b) in pairs.items()})
        report["cells"][f"{panel}/{seed}"] = dict(n=n, acc_v60=round(100 * acc_v / n, 2), acc_o70=round(100 * acc_o / n, 2),
            delta_pp=round(d, 2), delta_ci=[round(dl, 2), round(dh, 2)], tokens_v60=round(tok_v / n, 1), tokens_o70=round(tok_o / n, 1),
            saving_pct=round(sv, 1), saving_ci=[round(sl, 1), round(sh, 1)], passes=d >= 0.10 and sv >= 50)
    report["cells_passed"] = sum(c["passes"] for c in report["cells"].values()); report["cells_total"] = len(report["cells"])
    (HERE / "FV1_SCORES.json").write_text(json.dumps(report, indent=1))
    for k, c in report["cells"].items():
        print(f"{k:28s} n={c['n']} Δ {c['delta_pp']:+.2f} pp {c['delta_ci']}  save {c['saving_pct']}% {c['saving_ci']}  {'PASS' if c['passes'] else 'miss'}")
    print("cells passed", report["cells_passed"], "/", report["cells_total"], "| pairs", report["n_pairs"], "missing", report["missing_v60"], report["missing_o70"])

if __name__ == "__main__":
    main()
