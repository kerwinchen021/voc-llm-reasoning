"""Fit MathBench routing with no dependence on the number of displayed options."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve

from mathbench_late_route import PENALTIES, SHARES, calibrate, scores, stats
from mathbench_route_development import question_features, read_inputs
from mathbench_v60_confirmation import REG


def features(row):
    row = dict(row, author_format=row.get("author_format","scalar_choice"))
    raw, _ = question_features(row)
    return np.delete(raw,[4,5])


def fit(development, late):
    records, seeds, _, hit, gen = read_inputs(REG.with_name("cohort257.jsonl"), development)
    hits, costs = hit.copy(), gen.copy()
    bank = {r["id"]:i for i,r in enumerate(records)}
    observed = set()
    for file in sorted((late/"batches").glob("*.json")):
        for row in json.loads(file.read_text())["rows"]:
            i, j = bank[row["question"]], seeds.index(row["seed"])
            assert (i,j) not in observed and row["v60"]==[int(hit[i,j,1]),int(gen[i,j,1])]
            observed.add((i,j))
            if row["branch"]:
                answer = row["branch"]["numeric"]
                hits[i,j,1] = answer["correct"]
                costs[i,j,1] += answer["output_tokens"]
    assert len(observed) == len(records)*len(seeds)
    x = np.stack([features(r) for r in records])
    target = np.column_stack(((hits[:,:,0]-hits[:,:,1]).mean(axis=1),
                              (costs[:,:,0]-costs[:,:,1]).mean(axis=1),
                              costs[:,:,0].mean(axis=1), costs[:,:,1].mean(axis=1)))
    folds = np.array([int(sha256(r["id"].encode()).hexdigest()[:8],16)%5 for r in records])

    def select(mask):
        options = []
        for penalty in PENALTIES:
            candidates = np.zeros((mask.sum(),len(SHARES)),dtype=bool)
            for f in sorted(set(folds[mask])):
                own = mask & (folds==f)
                rest = mask & (folds!=f)
                forecast = scores(x,target,rest,own,penalty)
                cuts = [calibrate(x,target,rest,share,penalty) for share in SHARES]
                candidates[folds[mask]==f] = forecast[:,None]>=cuts
            for share,col in zip(SHARES,candidates.T,strict=True):
                outcome = stats(col,hits,costs,seeds,mask)
                saving = min(outcome["generated_saving_pct"].values())
                if saving>=50:
                    options.append((min(outcome["delta_pp"].values()),saving,penalty,share))
        _, _, penalty, share = max(options)
        cut = calibrate(x,target,mask,share,penalty)
        return penalty,share,cut

    validation = np.zeros(len(records),dtype=bool)
    inner = {}
    for f in sorted(set(folds)):
        keep = folds!=f
        penalty,share,cut = select(keep)
        validation[~keep] = scores(x,target,keep,~keep,penalty)>=cut
        inner[int(f)] = {"penalty":penalty,"share":share,"cut":cut if np.isfinite(cut) else None}
    checked = stats(validation,hits,costs,seeds,folds>=0)
    penalty,share,cut = select(folds>=0)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),1e-7)
    matrix = np.column_stack((np.ones(len(x)),(x-mean)/scale))
    reg = np.eye(matrix.shape[1])*penalty
    reg[0,0] = 0.
    weight = solve(matrix.T@matrix+reg,matrix.T@target,assume_a="pos")
    return {
        "model":"question-only ridge with two jointly estimated cost forecasts",
        "features":"same question metrics and answer-format flag as development, excluding option counts which differ between 4-choice MathBench and up to 10-choice MMLU-Pro",
        "mean":mean.tolist(),"scale":scale.tolist(),"weights":weight.tolist(),
        "outputs":["accuracy_gain_original70","cost_increment_original70",
                   "generated_original70","generated_v60_readout"],
        "regularization":penalty,"calibration_share":share,
        "cutoff":cut if np.isfinite(cut) else None,
        "nested_crossfit_development":checked,"outer_fit_settings":inner,
        "dev_audit_sha256":sha256((development/"AUDIT.json").read_bytes()).hexdigest(),
        "dev_readout_audit_sha256":sha256((late/"AUDIT.json").read_bytes()).hexdigest(),
    }


if __name__=="__main__":
    dev, late, dest = (Path(arg) for arg in sys.argv[1:])
    frozen = fit(dev,late)
    with dest.open("x") as f:
        json.dump(frozen,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({k:v for k,v in frozen.items() if k not in ("mean","scale","weights")},indent=2))

