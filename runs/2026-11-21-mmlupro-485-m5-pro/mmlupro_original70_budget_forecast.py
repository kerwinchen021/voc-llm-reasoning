"""Estimate the Original70 generation reference using only observable checkpoint data."""

import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_cap320_measured_routing import load
from mmlupro_cap320_paced_risk import align_batches
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_action_headroom import data_477, data_485
import portable_voc


NAME = "mmlupro-original70-budget-forecast-development"
PENALTY = 80.
LOWER_QUANTILE = .10


def forecast(train_x,test_x,observed,mode):
    if mode=="train_mean":
        return np.full(len(test_x),observed.mean())
    return np.maximum(1.,fit_ridge(train_x,test_x,observed,PENALTY))


def aggregate(values,batch_ids):
    groups,inverse = np.unique(batch_ids,return_inverse=True)
    return groups,np.bincount(inverse,weights=values)


def assess(predicted,bound,observed,raw320_cost,batches,seeds,test):
    tables = {}
    for seed in sorted(set(seeds[test])):
        chosen = test & (seeds==seed)
        actual,est,lower,spent = (aggregate(v[chosen],batches[chosen])[1] for v in
                                 (observed,predicted,bound,raw320_cost))
        truly_left = actual//2-spent
        lower_left = np.floor(lower/2)-spent
        tables[int(seed)] = dict(states=int(chosen.sum()),batches=len(actual),
            question_wape_pct=float(100*np.abs(predicted[chosen]-observed[chosen]).sum()/actual.sum()),
            batch_wape_pct=float(100*np.abs(est-actual).sum()/actual.sum()),
            estimate_bias_pct=float(100*(est.sum()/actual.sum()-1)),
            lower_budget_above_true_batches=int(np.sum(np.floor(lower/2)>actual//2)),
            lower_budget_disabled_usable_headroom_batches=int(np.sum((truly_left>0)&(lower_left<=0))),
            true_batch_headroom_tokens=int(truly_left.sum()),lower_batch_headroom_tokens=int(lower_left.sum()))
    return tables


def evaluate(x,observed,raw320,batches,folds,seeds,cohorts,mode,transfer):
    predicted,bound = np.zeros(len(x)),np.zeros(len(x))
    coverage = np.zeros(len(x),dtype=bool)
    if transfer:
        splits = [(cohorts!=cohort,cohorts==cohort) for cohort in np.unique(cohorts)]
    else:
        splits = [(folds!=fold,folds==fold) for fold in np.unique(folds)]
    calibration = []
    for train,test in splits:
        fitted = np.zeros(len(x))
        for inner in np.unique(folds[train]):
            learn = train & (folds!=inner)
            held = train & (folds==inner)
            fitted[held] = forecast(x[learn],x[held],observed[learn],mode)
        names,group_true = aggregate(observed[train],batches[train])
        _,group_prediction = aggregate(fitted[train],batches[train])
        assert (group_prediction>0).all()
        ratio = min(1.,float(np.quantile(group_true/group_prediction,LOWER_QUANTILE)))
        predicted[test] = forecast(x[train],x[test],observed[train],mode)
        bound[test] = ratio*predicted[test]
        assert not coverage[test].any()
        coverage[test] = True
        calibration.append(dict(training_batches=len(names),lower_multiplier=ratio,
            test_cohorts=np.unique(cohorts[test]).tolist(),test_folds=np.unique(folds[test]).tolist()))
    assert coverage.all() and (predicted>=bound).all()
    return dict(calibration=calibration,by_seed=assess(predicted,bound,observed,raw320,batches,seeds,coverage))


def run(root):
    sources,_,panels = load(root,("477","485"))
    for study,panel in panels.items():
        provider = data_477 if study=="477" else data_485
        _,keys,*_ = provider(root)
        _,questions,_,_ = controls(root,study)
        panel["question_features"] = np.asarray([features(questions[qid]) for qid,_ in keys])
        panel["batches"] = align_batches(root,study,provider,panel)
        panel["cohort"] = np.full(len(keys),study)
    joint = {k:np.concatenate([p[k] for p in panels.values()]) for k in panels["477"]}
    batch_meta = (joint["batches"],joint["folds"],joint["seeds"],joint["cohort"])
    labels,cost320 = joint["original"][:,1],joint["records"][:,0,1]
    design = {"train_mean":joint["question_features"],"question_only":joint["question_features"],
              "before_readout_320":np.c_[joint["features"],joint["pressure"]]}
    result = {tag:{method:evaluate(x,labels,cost320,*batch_meta,method,transfer)
                   for method,x in design.items()}
              for tag,transfer in (("grouped_folds",False),("across_cohorts",True))}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states={k:len(v["seeds"]) for k,v in panels.items()},sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),lower_ratio_quantile=LOWER_QUANTILE,results=result,
        scope="Exposed development data. Forecast target is the cost of Original70. No Original70 "
        "answer, action, tokens or timing are predictor inputs. Both seeds for a question and all "
        "states in a real batch stay in one fold. Transfer fits one cohort and forecasts the other. "
        "The conservative multiplier comes from held training folds only. It describes empirical "
        "coverage, without a guarantee on a new cohort. No policy fits or independent inference."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for tag,entries in result.items():
        for mode,entry in entries.items():
            print(tag,mode,{s:(round(r["batch_wape_pct"],2),round(r["estimate_bias_pct"],2),
                r["lower_budget_above_true_batches"],r["lower_budget_disabled_usable_headroom_batches"])
                for s,r in entry["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
