"""Write a small synthetic RES_DIR in exactly the format collect_exits.py produces, so that the CPU half of the pipeline
(train_eval.py -> make_table.py -> export_policy.py) can be run end-to-end in seconds without a GPU or the 4,400-row bank.

The data are random but not meaningless: the chance that an early exit is correct rises along each trajectory and is
visible in the first hidden-state dimension, so a working controller should learn to stop later on harder rows.

Usage: python make_synthetic_bank.py OUT_DIR [--questions 40] [--seeds 2] [--pcadim 8] [--seed 0]
Writes OUT_DIR/{shard_000.jsonl, shard_000.npy, cohort.jsonl, ref.json}."""
import argparse
import json
import os

import numpy as np


def make_bank(out_dir, questions=40, seeds=2, pcadim=8, seed=0, max_len=40):
    rng = np.random.RandomState(seed)
    os.makedirs(out_dir, exist_ok=True)
    cohort, rows, states, ref = [], [], [], {}
    h0 = 0
    for qi in range(questions):
        qid = f"synth:{qi}"
        answer = str(qi + 2)
        cohort.append(dict(id=qid, question=f"What is {qi} + 2?", answer=answer, grader="numeric_v2"))
        difficulty = rng.uniform(0.2, 1.0)
        for s in range(seeds):
            n = int(rng.randint(5, max_len))
            ramp = np.clip(np.linspace(0.05, 1.0, n) / difficulty, 0, 0.97)
            correct_now = rng.rand(n) < ramp
            ans = [answer if c else str(qi + 3) for c in correct_now]
            ans[0] = None if rng.rand() < 0.3 else ans[0]          # some exits fail to produce an answer
            h = rng.randn(n, 2, pcadim).astype(np.float16)
            h[:, 0, 0] = (ramp * 3 + rng.randn(n) * 0.3).astype(np.float16)
            states.append(h)
            final_ok = bool(rng.rand() < min(0.98, 1.1 / (1 + difficulty)))
            rows.append(dict(panel="synth", id=qid, seed=103303 + s, n=n, h0=h0, prefix=64,
                             ans=ans, an=[int(rng.randint(2, 8)) for _ in range(n)],
                             alp=[float(-rng.rand()) if a is not None else None for a in ans],
                             lp=[float(-rng.rand()) for _ in range(n)], ent=[float(rng.rand() * 2) for _ in range(n)],
                             v60_correct=final_ok, v60_cost=64 + n + 5))
            ref[f"synth|{qid}|{103303 + s}"] = [float(rng.rand() < 0.5), float(64 + 2 * n)]
            h0 += n
    with open(os.path.join(out_dir, "shard_000.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.save(os.path.join(out_dir, "shard_000.npy"), np.concatenate(states))
    with open(os.path.join(out_dir, "cohort.jsonl"), "w") as f:
        for q in cohort:
            f.write(json.dumps(q) + "\n")
    with open(os.path.join(out_dir, "ref.json"), "w") as f:
        json.dump({"base_o70_5090": {"res": ref}}, f)
    return len(rows), h0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--pcadim", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.questions < 8:
        ap.error("--questions must be at least 8 (train_eval.py cross-fits by question)")
    n, pos = make_bank(a.out_dir, a.questions, a.seeds, a.pcadim, a.seed)
    print(f"wrote {n} trajectories, {pos} decision points to {a.out_dir}")
    print(f"next: VOC_DATA={a.out_dir} VOC_COHORTS=cohort.jsonl PCADIM={a.pcadim} LAMS='0.05 0.2 0.4' "
          f"python train_eval.py {a.out_dir} {a.out_dir}/ref.json {a.out_dir}/out.json")


if __name__ == "__main__":
    main()
