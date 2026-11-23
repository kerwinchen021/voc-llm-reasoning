"""Cross-fit a serial fallback after the complete short path on paired MMLU-Pro traces."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_capped_gate import verified_value
from mathbench_route_development import fit_ridge, metrics, prefix_features
from mathbench_transfer_fit import features
from mmlupro_full_group_gate import PENALTIES, PRICES, physical_pairs
from mmlupro_route_confirmation import SEEDS, options
from voc_baseline.grading import extract_answer, numeric_value


def value(text):
    try:
        return numeric_value(extract_answer(text) or "")
    except ValueError:
        return None


def observe(problem, trace):
    offered = {numeric_value(x) for x in options(problem)}
    before = value(trace["v60_before_readout"])
    after = value(trace["accepted"])
    readout = trace.get("late_readout")
    rationale = (trace.get("answer") or {}).get("text","")
    try:
        result=verified_value(problem,rationale)
    except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):
        result=None
    return [
        *prefix_features(trace,[float(x) for x in offered]),
        before in offered,
        after in offered,
        before is not None and before==after,
        bool(readout), float(readout["margin"]) if readout else 0.,
        result is not None, result is not None and Fraction(result)==after,
        trace["output_tokens"],
    ]


def oracle(hits,cost):
    output={}
    for j,seed in enumerate(SEEDS):
        base_hit=hits[:,j,0].sum()
        target=base_hit+1
        cheap_hit=hits[:,j,1].sum()
        candidates=np.sort(cost[:,j,0][(hits[:,j,0]>hits[:,j,1])])
        needed=max(0,int(target-cheap_hit))
        total=int(cost[:,j,1].sum())
        paid=int(candidates[:needed].sum())
        output[seed]={
            "minimum_extra_original70_calls":needed,
            "available_strict_repairs":len(candidates),
            "minimum_generated_cost_at_accuracy_goal":total+paid if needed<=len(candidates) else None,
            "max_saving_pct_at_accuracy_goal":100*(1-(total+paid)/cost[:,j,0].sum()) if needed<=len(candidates) else None,
        }
    return output


def run(root):
    control=root/"mmlupro-477-route-confirmation"
    full=root/"mmlupro-477-full-batch-development"
    records,hits,cost=physical_pairs(control,full)
    stored={}
    for file in sorted((full/"batches").glob("*.json")):
        for row in json.loads(file.read_text())["rows"]:
            key=row["id"],row["seed"]
            assert key not in stored
            stored[key]=row
    x=np.array([[np.r_[features(problem),observe(problem["question"],stored[problem["id"],seed])]
                 for seed in SEEDS] for problem in records])
    n=len(records)
    y=np.stack((hits[:,:,0]-hits[:,:,1],cost[:,:,0]),axis=2)
    fold=np.array([int(sha256(row["id"].encode()).hexdigest()[:8],16)%5 for row in records])
    prices=(*PRICES,float("inf"))

    def predict(train,test,penalty):
        result=fit_ridge(x[train].reshape(-1,x.shape[-1]),x[test].reshape(-1,x.shape[-1]),
                         y[train].reshape(-1,2),penalty)
        return (result[:,0]/np.maximum(100,result[:,1])).reshape(test.sum(),len(SEEDS))

    retained={}
    final=np.zeros((n,len(SEEDS)),dtype=bool)
    diagnostic={(p,c):np.zeros_like(final) for p in PENALTIES for c in prices}
    for f in range(5):
        train,test=fold!=f,fold==f
        selected=[]
        for penalty in PENALTIES:
            train_score=np.zeros((train.sum(),len(SEEDS)))
            for g in range(5):
                if g==f:
                    continue
                train_score[fold[train]==g]=predict(train&(fold!=g),fold==g,penalty)
            eval_score=predict(train,test,penalty)
            for price in prices:
                diagnostic[penalty,price][test]=eval_score>price
                m=metrics(train_score>price,hits[train],cost[train],SEEDS,True)
                saving=min(m["generated_saving_pct"].values())
                if saving>=50:
                    selected.append((min(m["delta_pp"].values()),saving,penalty,price))
        if selected:
            _,_,penalty,price=max(selected)
            final[test]=diagnostic[penalty,price][test]
            retained[f]={"penalty":penalty,"price":price if np.isfinite(price) else None}
        else:
            retained[f]=None
    report={
        "scope":"Development. Both seeds for a question stay together. Only the paid short-path trace and question enter the prediction. A fallback pays the entire short path and the complete Original70 output again.",
        "oracle_same_cost_menu":oracle(hits,cost),
        "selected_folds":retained,
        "nested":metrics(final,hits,cost,SEEDS,True),
        "diagnostic":{str(k):metrics(v,hits,cost,SEEDS,True) for k,v in diagnostic.items()},
    }
    p=full/"POSTREADOUT_COUNTERFACTUAL_DEVELOPMENT.json"
    p.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="diagnostic"},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

