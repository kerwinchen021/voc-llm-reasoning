"""Evaluate a serial fallback after numeric readout with all fallback tokens charged."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_transfer_fit import features
from mathbench_route_development import fit_ridge, metrics, prefix_features, question_features, read_inputs
from mathbench_v60_confirmation import REG
from voc_baseline.grading import extract_answer, numeric_value


PENALTIES = (12,50,150)
SHARES = (0.,.04,.08,.12,.16)


def load(root):
    source = root/"mathbench-v60-confirmation"
    late = root/"mathbench-late-choice-development"
    records,seeds,pairs,hits,costs = read_inputs(REG.with_name("cohort257.jsonl"),source)
    raw = {}
    for file in sorted((late/"batches").glob("*.json")):
        for row in json.loads(file.read_text())["rows"]:
            key=row["question"],row["seed"]
            assert key not in raw
            raw[key]=row
    assert len(raw)==514
    stage, scores, spent = [], hits.copy(), costs.copy()
    for i,record in enumerate(records):
        options = question_features(record)[1]
        question_vector = features(record)
        by_seed = []
        for j,seed in enumerate(seeds):
            key=record["id"],seed
            heard=raw[key]
            observed=pairs[key][1]
            assert heard["v60"]==[int(hits[i,j,1]),int(costs[i,j,1])]
            choice=(heard["branch"] or {}).get("numeric")
            if choice:
                try:
                    same = numeric_value(extract_answer(observed["accepted"]) or "")==numeric_value(choice["value"])
                except ValueError:
                    same = False
                scores[i,j,1] = choice["correct"]
                spent[i,j,1] += choice["output_tokens"]
                details = [True,heard["in_set"],float(choice["margin"]),same]
            else:
                details = [False,heard.get("in_set",False),0.,False]
            by_seed.append([*question_vector,*prefix_features(observed,options),*details])
        stage.append(by_seed)
    return records,seeds,np.array(stage),scores,spent


def run(root):
    records,seeds,x,hit,cost = load(root)
    folds = np.array([int(sha256(row["id"].encode()).hexdigest()[:8],16)%5 for row in records])
    gain = hit[:,:,0]-hit[:,:,1]
    target = np.stack((gain,cost[:,:,0]),axis=2)

    def predict(train, test, penalty):
        model = fit_ridge(x[train].reshape(-1,x.shape[-1]), x[test].reshape(-1,x.shape[-1]),
                          target[train].reshape(-1,2),penalty)
        return (model[:,0]/np.maximum(100,model[:,1])).reshape(test.sum(),len(seeds))

    def threshold(train,share,penalty):
        if not share:
            return float("inf")
        cutoffs = []
        for j in sorted(set(folds[train])):
            held = (folds==j)&train
            kept = (folds!=j)&train
            cutoffs.extend(predict(kept,held,penalty).flatten())
        return np.quantile(cutoffs,1-share)

    outer = {}
    pick = np.zeros(gain.shape,dtype=bool)
    diagnostic = {}
    for f in sorted(set(folds)):
        train, test = folds!=f,folds==f
        candidates = []
        for penalty in PENALTIES:
            eval_scores = np.zeros((train.sum(),len(seeds)))
            thresholds = {share:np.zeros(eval_scores.shape) for share in SHARES}
            for inner in sorted(set(folds[train])):
                held, kept = (folds==inner)&train,(folds!=inner)&train
                idx = folds[train]==inner
                eval_scores[idx] = predict(kept,held,penalty)
                for share in SHARES:
                    thresholds[share][idx] = threshold(kept,share,penalty)
            for share in SHARES:
                matching = eval_scores>=thresholds[share]
                report = metrics(matching,hit[train],cost[train],seeds,True)
                saving = min(report["generated_saving_pct"].values())
                if saving>=50:
                    candidates.append((min(report["delta_pp"].values()),saving,penalty,share))
                array = diagnostic.setdefault((penalty,share),np.zeros_like(pick))
                array[test] = predict(train,test,penalty)>=threshold(train,share,penalty)
        _,_,penalty,share = max(candidates)
        pick[test] = diagnostic[penalty,share][test]
        outer[int(f)] = {"penalty":penalty,"requested_fallback_share":share}
    both = metrics(pick,hit,cost,seeds,True)
    result = {
        "scope":"Nested question-grouped development replay. Charge full v60-plus-readout outputs on every row and charge the entire Original70 output again when fallback is selected.",
        "late_baseline":metrics(np.zeros_like(pick),hit,cost,seeds,True),
        "nested_fallback":both,
        "selected_by_outer_fold":outer,
        "fixed_diagnostic":{str(key):metrics(picks,hit,cost,seeds,True) for key,picks in diagnostic.items()},
    }
    path=root/"mathbench-late-choice-development"/"POSTREADOUT_FALLBACK_DEVELOPMENT.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({key:value for key,value in result.items() if key!="fixed_diagnostic"},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

