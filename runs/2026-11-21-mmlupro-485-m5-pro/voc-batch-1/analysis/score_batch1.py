"""Score voc-batch-1 (v60 prefix x cap variants) against same-hardware Original70, per MATRIX_PLAN split.

Rule (fixed before results):
  * Selection set = questions with sha256("voc-matrix-holdout/"+id) % 5 != 0; hold-out = the rest.
  * Per variant, on the selection set: accuracy delta vs Original70 (pp, paired bootstrap CI) and generated saving,
    per panel x seed (4 cells). Reference p64_c512 comes from v60-signal (same hardware, RTX 5090).
  * Eligible: all 4 cells saving >= 50%. Winner: max worst-cell delta, ties by mean saving.
  * Hold-out: evaluated once for the winner and for p64_c512 only.

Usage: python3 score_batch1.py --batch <voc-batch-1 out> --ref <v60-signal out> --o70 <o70-5090 out>
                               --out BATCH1_SCORES.json
"""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_v60_signal import load, ok, summarise


def holdout(pid):
    return int(hashlib.sha256(("voc-matrix-holdout/" + pid).encode()).hexdigest(), 16) % 5 == 0


def load_batch(out_dir):
    V = {}
    for f in sorted(glob.glob(str(Path(out_dir) / "batches" / "*" / "*" / "*.json"))):
        b = json.load(open(f))
        vid = b["variant"]["id"]
        for r in b["arm"]["rows"]:
            V.setdefault(vid, {})[(r["id"], int(b["seed"]))] = dict(panel=b["panel"], ok=ok(r["correct"]), gen=int(r["output_tokens"]))
    return V


def cells(rows):
    out = {}
    for panel in sorted({r["panel"] for r in rows}):
        for seed in sorted({r["seed"] for r in rows}):
            S = [r for r in rows if r["panel"] == panel and r["seed"] == seed]
            if S:
                out[f"{panel}/{seed}"] = summarise(S, np.array([[r["ok"], r["gen"]] for r in S], float))
    return out


def rows_for(variant, O, keys):
    return [dict(id=k[0], seed=k[1], panel=O[k]["panel"], ok=variant[k]["ok"], gen=variant[k]["gen"],
                 o70_ok=ok(O[k]["row"]["correct"]), o70_gen=int(O[k]["row"]["output_tokens"])) for k in keys]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, nargs="+"); ap.add_argument("--ref", required=True); ap.add_argument("--o70", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-save", type=float, default=50.0)
    ap.add_argument("--anchor", default="p64_c512", help="always scored once on hold-out besides the winner")
    a = ap.parse_args()
    O = load(a.o70, "original70")
    V = {}
    for b in a.batch:
        V.update(load_batch(b))
    R = load(a.ref, "v60_512")
    V["p64_c512"] = {k: dict(panel=v["panel"], ok=ok(v["row"]["correct"]), gen=int(v["row"]["output_tokens"])) for k, v in R.items()}
    res = {"selection": {}, "holdout": {}, "missing": {}}
    for vid, var in V.items():
        keys = [k for k in O if k in var]
        res["missing"][vid] = len([k for k in O if k not in var])
        sel = [k for k in keys if not holdout(k[0])]
        c = cells(rows_for(var, O, sel))
        res["selection"][vid] = dict(cells=c, worst_pp=min(x["delta_pp"] for x in c.values()),
                                     min_save=min(x["saving_pct"] for x in c.values()),
                                     mean_save=round(float(np.mean([x["saving_pct"] for x in c.values()])), 2))
    elig = {n: r for n, r in res["selection"].items() if r["min_save"] >= a.min_save and res["missing"][n] == 0}
    res["winner"] = max(elig, key=lambda n: (elig[n]["worst_pp"], elig[n]["mean_save"])) if elig else None
    for vid in dict.fromkeys([res["winner"], a.anchor]):
        if vid:
            var = V[vid]
            hold = [k for k in O if k in var and holdout(k[0])]
            c = cells(rows_for(var, O, hold))
            res["holdout"][vid] = dict(cells=c, passes=sum(x["delta_pp"] >= 0.10 and x["saving_pct"] >= 50 for x in c.values()))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for n, r in sorted(res["selection"].items(), key=lambda kv: -kv[1]["worst_pp"]):
        print(f"{n:12s} worst {r['worst_pp']:+6.2f} minsave {r['min_save']:5.1f} missing {res['missing'][n]}")
    print("winner", res["winner"])
    for n, r in res["holdout"].items():
        print("holdout", n, r["passes"], {k: (x["delta_pp"], x["saving_pct"]) for k, x in r["cells"].items()})


if __name__ == "__main__":
    main()
