"""Synthetic batches in the exact run_signal_acquisition output format, with a planted signal:
low entropy late in the answer predicts that the current read-out is already correct."""
import json, random
from pathlib import Path
import numpy as np
rng = np.random.default_rng(0); random.seed(0)
root = Path("synthetic"); (root/"out"/"batches").mkdir(parents=True, exist_ok=True)
for panel, n in (("mmlupro477", 160), ("tabmwp623", 160)):
    cohort = root/f"cohort_{panel}.jsonl"; rows=[]
    for i in range(n):
        opts = [str(v) for v in rng.choice(np.arange(1, 200), 5, replace=False)]
        rows.append(dict(id=f"{panel}:{i}", question="Q? Answer choices are "+", ".join(opts)+". Give the numerical value.", answer=opts[rng.integers(5)], opts=opts))
    cohort.write_text("\n".join(json.dumps({k:v for k,v in r.items() if k!='opts'}) for r in rows)+"\n")
    for b in range(0, n, 8):
        for seed in (103303, 103307):
            arm_rows, sigs, reads = [], {}, {}
            for r in rows[b:b+8]:
                opts=r["opts"]; truth=opts.index(r["answer"])
                easy = rng.random()<0.5
                A = int(rng.integers(150, 900)); C = int(rng.integers(0, 300)) if rng.random()<0.3 else 0
                final_ok = rng.random() < (0.75 if easy else 0.35)
                early_ok = easy and rng.random()<0.8
                ent = lambda L, low: list(np.round(rng.gamma(1.0, 0.25 if low else 0.9, L), 4))
                sig = {"prefix": {"lp": list(-rng.gamma(1,0.3,256)), "ent": ent(256, easy), "gap": list(rng.gamma(2,1,256))},
                       "answer": {"lp": list(-rng.gamma(1,0.3,A)), "ent": ent(A, easy), "gap": list(rng.gamma(2,1,A))}}
                if C: sig["continuation"] = {"lp": list(-rng.gamma(1,0.3,C)), "ent": ent(C, easy), "gap": list(rng.gamma(2,1,C))}
                def scores(ok):
                    s = rng.normal(-3, 0.5, 5); 
                    if ok: s[truth] += 1.0
                    return list(np.round(s,4))
                marks = {str(k): scores(early_ok and k>=64) for k in (0,32,64,128,192,256,384,512,768) if k < A}
                reads[r["id"]] = {"options": opts, "state256": scores(False), "answer": marks}
                raw = {"action": "CONTINUE" if C else "STOP", "answer": {"token_ids": [1]*A},
                       "continuation": {"token_ids": [1]*C} if C else None}
                arm_rows.append({"problem_id": r["id"], "seed": seed, "correct": bool(final_ok),
                                 "output_tokens": 256+C+A, "raw": raw, "original_state": {"reasoning": [1]*256}})
                sigs[r["id"]] = sig
            (root/"out"/"batches"/panel).mkdir(exist_ok=True)
            json.dump(dict(panel=panel, seed=seed, ids=[r["id"] for r in rows[b:b+8]], arms={"original70": {"rows": arm_rows}},
                           signals=sigs, readouts=reads), open(root/"out"/"batches"/panel/f"{b//8:03d}-{seed}.json","w"))
print("ok")
