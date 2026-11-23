"""Synthetic v60-signal and signal-acquisition batches with a planted signal:
low v60 token entropy -> v60 read-outs already right; high entropy on 'deep' questions -> Original70 helps."""
import json
from pathlib import Path
import numpy as np
rng = np.random.default_rng(0)
root = Path("syn"); 
for sub in ("v60/batches", "o70/batches"): (root / sub).mkdir(parents=True, exist_ok=True)
for panel, n in (("mmlupro477", 200), ("tabmwp623", 200)):
    rows = []
    for i in range(n):
        opts = [str(v) for v in rng.choice(np.arange(1, 300), 5, replace=False)]
        rows.append(dict(id=f"{panel}:{i}", question="Q Answer choices are " + ", ".join(opts) + ". Give the numerical value.",
                         answer=opts[rng.integers(5)], opts=opts))
    (root / f"cohort_{panel}.jsonl").write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "opts"}) for r in rows) + "\n")
    for b in range(0, n, 8):
        for seed in (103303, 103307):
            V = dict(panel=panel, seed=seed, arms={"v60_512": {"rows": []}}, signals={}, readouts={})
            O = dict(panel=panel, seed=seed, arms={"original70": {"rows": []}}, signals={}, readouts={})
            for r in rows[b:b + 8]:
                kind = rng.choice(["easy", "deep", "hopeless"], p=[.4, .35, .25])
                truth = r["opts"].index(r["answer"])
                A = int(rng.integers(200, 512))
                ent = {"easy": .3, "deep": 1.4, "hopeless": 1.0}[kind]
                sig = {k: {"lp": list(-rng.gamma(1, .3, L)), "ent": list(rng.gamma(2, ent / 2, L)), "gap": list(rng.gamma(2, 1, L))}
                       for k, L in (("prefix", 64), ("answer", A))}
                def sc(good):
                    s = rng.normal(-3, .5, 5)
                    if good: s[truth] += 1.2
                    return list(np.round(s, 3))
                early = kind == "easy" and rng.random() < .8
                V["readouts"][r["id"]] = {"options": r["opts"], "state64": sc(False),
                                          "answer": {str(k): sc(early and k >= 64) for k in (0, 32, 64, 128, 224, 320, 384, 448) if k < A}}
                V["signals"][r["id"]] = sig
                v_ok = {"easy": rng.random() < .8, "deep": rng.random() < .25, "hopeless": rng.random() < .1}[kind]
                o_ok = {"easy": rng.random() < .8, "deep": rng.random() < .7, "hopeless": rng.random() < .12}[kind]
                V["arms"]["v60_512"]["rows"].append(dict(id=r["id"], problem_id=r["id"], seed=seed, correct=bool(v_ok), output_tokens=64 + A + 6))
                O["arms"]["original70"]["rows"].append(dict(problem_id=r["id"], seed=seed, correct=bool(o_ok), output_tokens=int(rng.integers(500, 1400))))
            for d, sub in ((V, "v60"), (O, "o70")):
                (root / sub / "batches" / panel).mkdir(exist_ok=True)
                json.dump(d, open(root / sub / "batches" / panel / f"{b // 8:03d}-{seed}.json", "w"))
print("ok")
