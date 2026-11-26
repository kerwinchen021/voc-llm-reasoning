"""Estimate separately whether an uncapped correction helps or harms."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from mathbench_route_development import fit_ridge
from mmlupro_cap512_continuation import NAME as CONTINUATION
from mmlupro_cap512_joint_routing import load_panel
from mmlupro_cap512_residual_routing import ACTIONS, RESTART, evaluate
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-retry-risk-development"
PENALTIES = (2., 10., 50.)


def fit_logistic(x, y, penalty):
    rate = (y.sum() + .5) / (len(y) + 1)
    if len(y)<2 or (y == y[0]).all():
        return {"constant":float(rate)}
    keep = x.std(axis=0)>1e-7
    avg, scale = x[:,keep].mean(axis=0),x[:,keep].std(axis=0)
    train = np.c_[np.ones(len(x)),np.clip((x[:,keep]-avg)/scale,-6,6)]
    initial = np.r_[logit(rate),np.zeros(keep.sum())]
    reg = np.r_[.02,np.full(keep.sum(),penalty)]

    def objective(weights):
        values = train @ weights
        displacement = weights-initial
        loss = np.logaddexp(0,values).sum() - y @ values + .5*(reg*displacement) @ displacement
        gradient = train.T @ (expit(values)-y) + reg*displacement
        return loss,gradient

    result = minimize(objective,initial,jac=True,method="L-BFGS-B")
    assert result.success, result.message
    return dict(columns=np.flatnonzero(keep).tolist(), center=avg.tolist(), scale=scale.tolist(), weight=result.x.tolist())


def logistic_probability(model, test):
    if "constant" in model:
        return np.full(len(test),model["constant"])
    scaled = (test[:,model["columns"]]-model["center"])/model["scale"]
    held = np.c_[np.ones(len(test)),np.clip(scaled,-6,6)]
    return expit(held @ model["weight"])


def logistic(x, y, test, penalty):
    return logistic_probability(fit_logistic(x,y,penalty),test)


def separate_risks(incumbent, conditioned):
    def predict(x, train, test, target, penalty):
        labels = target[:, 0]
        old = incumbent[train].astype(bool)
        if conditioned:
            p_old = logistic(x[train],old,x[test],penalty)
            next_hit = old.astype(int) + labels
            corrects = logistic(x[train[~old]],next_hit[~old],x[test],penalty)
            regresses = logistic(x[train[old]],1-next_hit[old],x[test],penalty)
            gain = (1-p_old)*corrects - p_old*regresses
        else:
            corrects = logistic(x[train],labels==1,x[test],penalty)
            regresses = logistic(x[train],labels==-1,x[test],penalty)
            gain = corrects-regresses
        cost = fit_ridge(x[train],x[test],target[:,1:],80.)[:,0]
        return np.c_[gain,cost]
    return predict


def add_categories(design, keys, cohort_file):
    subjects = {row["id"]:row["category"] for row in map(json.loads,cohort_file.read_text().splitlines())}
    categories = sorted(set(subjects.values()))
    one_hot = np.array([[value==subjects[q] for value in categories] for q,_ in keys])
    return np.c_[design,one_hot],categories


def run(root):
    start = perf_counter()
    sources,batches,arrays,keys = load_panel(root,complete_retries=True)
    design,_,ledger,available,*_ = arrays
    cohort_file = REG.with_name("cohort477.jsonl")
    augmented,categories = add_categories(design,keys,cohort_file)
    allowed = available.copy()
    selected = {ACTIONS.index(name) for name in ("restart_short","blind_readout_224")}
    allowed[:,[j for j in RESTART if j not in selected]] = False
    anchor = read(root/CONTINUATION/"AUDIT.json")["result"]["nested"]["raw_capped_draft"]
    result = {"category_ridge":evaluate(*arrays,anchor,restart_panel=(augmented,ledger,allowed))}
    for name,conditional in (("marginal_events",False),("conditional_events",True)):
        result[name] = evaluate(*arrays,anchor,restart_panel=(augmented,ledger,allowed),
            restart_predictor=separate_risks(ledger[:,0,0],conditional),restart_penalties=PENALTIES)
    output = root/NAME
    output.mkdir(exist_ok=True)
    receipt = dict(states=len(keys),batches=batches,sources=sources,seconds=perf_counter()-start,
        runner_sha256=portable_voc.hash_file(Path(__file__)),cohort_sha256=portable_voc.hash_file(cohort_file),
        categories=categories,results=result,scope="Exposed development only. Source benchmark category can be known "
        "before the answer. Fit improvement and harm events with capped continuations held fixed, then select only "
        "two uncapped actions under the residual output-budget constraint. Fitting and calibration keep both seeds "
        "of a question in the same held group. No new model requests or independent validation.")
    tmp = output/"AUDIT.next"
    tmp.write_text(json.dumps(receipt,indent=2)+"\n")
    tmp.replace(output/"AUDIT.json")
    print(json.dumps({k:v["residual_correction"] for k,v in result.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
