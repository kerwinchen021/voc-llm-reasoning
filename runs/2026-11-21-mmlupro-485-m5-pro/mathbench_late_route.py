"""Fit a causal pre-route around the fixed numeric-choice readout on development data."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge, metrics, question_features, read_inputs


PENALTIES = (12, 50, 150)
SHARES = (0., .04, .08, .12, .16, .20, .24, .28)
MAX_SPEND = .50


def scores(X, target, keep, predict, penalty):
    forecast = fit_ridge(X[keep], X[predict], target[keep], penalty)
    return forecast[:,0] / np.maximum(100,forecast[:,1])


def calibrate(X,target,index,quota,penalty):
    held = np.zeros(index.sum())
    inner = np.arange(index.sum()) % 4
    for block in range(4):
        train, test = inner!=block, inner==block
        held[test] = scores(X[index],target[index],train,test,penalty)
    if quota==0:
        return float("inf")
    return np.quantile(held, 1-quota)


def stats(picks,hits,costs,seeds,index):
    return metrics(np.repeat(picks[:,None],len(seeds),axis=1),hits[index],costs[index],seeds,False)


def run(cohort, source, late):
    questions,seeds,_,hits,costs = read_inputs(cohort,source)
    readout = {}
    for file in sorted((late/"batches").glob("*.json")):
        for row in json.loads(file.read_text())["rows"]:
            key = row["question"],row["seed"]
            assert key not in readout
            readout[key] = row
    assert len(readout)==len(questions)*len(seeds)
    new_hit,new_cost = hits.copy(),costs.copy()
    for j,q in enumerate(questions):
        for k,s in enumerate(seeds):
            saved = readout[q["id"],s]
            assert saved["v60"]==[int(hits[j,k,1]), int(costs[j,k,1])]
            if saved["branch"]:
                outcome = saved["branch"]["numeric"]
                new_hit[j,k,1] = outcome["correct"]
                new_cost[j,k,1] += outcome["output_tokens"]

    X = np.stack([question_features(row)[0] for row in questions])
    difference = (new_hit[:,:,0]-new_hit[:,:,1]).mean(axis=1)
    spend = (new_cost[:,:,0]-new_cost[:,:,1]).mean(axis=1)
    target = np.column_stack((difference,spend))
    fold = np.array([int(sha256(row["id"].encode()).hexdigest()[:8],16)%5 for row in questions])
    outer = {}
    diagnostics = {}
    for penalty in PENALTIES:
        for share in SHARES:
            pick = np.zeros(len(questions),dtype=bool)
            for f in range(5):
                keep = fold!=f
                cut = calibrate(X,target,keep,share,penalty)
                pick[~keep] = scores(X,target,keep,~keep,penalty)>=cut
            diagnostics[f"{penalty}|{share:.2f}"] = stats(pick,new_hit,new_cost,seeds,fold>=0)

    for f in range(5):
        train = fold!=f
        ids = np.flatnonzero(train)
        options = []
        for penalty in PENALTIES:
            constrained = np.zeros((len(ids),len(SHARES)),dtype=bool)
            for inner in range(5):
                if inner==f:
                    continue
                fit = train & (fold!=inner)
                hold = fold==inner
                forecast = scores(X,target,fit,hold,penalty)
                cuts = [calibrate(X,target,fit,s,penalty) for s in SHARES]
                constrained[fold[train]==inner] = forecast[:,None]>=cuts
            for share,column in zip(SHARES,constrained.T,strict=True):
                m = stats(column,new_hit,new_cost,seeds,train)
                if min(m["generated_saving_pct"].values())>=100*MAX_SPEND:
                    options.append((min(m["delta_pp"].values()),min(m["generated_saving_pct"].values()),
                                    penalty,share))
        if not options:
            raise ValueError("Even the unmodified cheap route failed to save half on the training folds")
        _, _, penalty, share = max(options)
        cut = calibrate(X,target,train,share,penalty)
        pick = scores(X,target,train,~train,penalty)>=cut
        outer[f] = {"penalty":penalty,"share":share,
                    "picks":{q["id"]:bool(t) for q,t in zip(np.array(questions)[~train],pick)},
                    "metrics":stats(pick,new_hit,new_cost,seeds,~train)}
    picks = {q:choice for item in outer.values() for q,choice in item["picks"].items()}
    nested = stats(np.array([picks[q["id"]] for q in questions]),new_hit,new_cost,seeds,fold>=0)
    report = {"development_n":len(questions),
              "evaluation":"Both seeds for each question stay together. Single fixed choice-readout arm. Within each outer split fit and tune a question-only preference using other questions. A query uses only its own features and a calibration cutoff.",
              "source_audit_sha256":sha256((source/"AUDIT.json").read_bytes()).hexdigest(),
              "late_readout_audit_sha256":sha256((late/"AUDIT.json").read_bytes()).hexdigest(),
              "nested_results":nested,"outer_folds":outer,"fixed_setting_diagnostic":diagnostics,
              "cost_scope":"Generated-token replay from measured rows. Full mixed-run input token and elapsed time metrics require a fresh run."}
    (late/"NESTED_ROUTER_DEVELOPMENT.json").write_text(json.dumps(report,indent=2)+"\n")
    best = max((m for m in diagnostics.items() if min(m[1]["generated_saving_pct"].values())>=50),
               key=lambda m:min(m[1]["delta_pp"].values()))
    print(json.dumps({"nested":nested,"best_fixed_diagnostic":best,
                      "fold_shares":{f:p["share"] for f,p in outer.items()}}, indent=2))


if __name__=="__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))

