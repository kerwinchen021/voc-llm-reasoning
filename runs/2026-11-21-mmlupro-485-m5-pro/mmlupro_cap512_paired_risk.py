"""Estimate continuation gains from same-draft action pairs, including ties."""

from itertools import combinations
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_risk import NAME as POOLED, action_features
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, logistic, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-paired-risk-development"


def paired_risks(ledger, labels):
    profiles = np.row_stack((np.zeros(action_features(labels).shape[1]),action_features(labels)))
    profiles = np.c_[profiles,np.arange(len(labels))==0]
    columns = np.arange(len(labels))
    left,right = np.asarray(list(combinations(columns,2))).T
    against_control = left==0

    def pair_features(x,left,right):
        first,second = profiles[left],profiles[right]
        difference = second-first
        scale = np.sign(first[:,-1]-second[:,-1])
        symmetric = np.c_[x,first+second,np.abs(difference)]
        orientation = np.c_[x*scale[:,None],difference]
        return symmetric,orientation

    def estimate(x, train, test, available, arms, penalty):
        assert tuple(arms)==tuple(columns[1:])
        has_pair = available[train[:,None],left] & available[train[:,None],right]
        source,pair = np.nonzero(has_pair)
        predictions = np.zeros((len(test),len(columns),2))
        if not len(pair):
            return predictions
        known = train[source]
        old,new = left[pair],right[pair]
        observed,orientation = pair_features(x[known],old,new)
        delta = ledger[known,new,0]-ledger[known,old,0]
        informative = delta!=0

        hold = np.repeat(test,len(arms))
        baseline = np.tile(left[against_control],len(test))
        alternatives = np.tile(right[against_control],len(test))
        design,direction = pair_features(x[hold],baseline,alternatives)
        per_state = len(known)/len(np.unique(known))
        disagreement = logistic(observed,informative,design,penalty*per_state)
        decisive = orientation[informative]
        side = delta[informative]>0
        # Mirrored orientations prevent the ranking head from favoring an arbitrary pair order.
        wins = logistic(np.row_stack((decisive,-decisive)),np.r_[side,~side],direction,2*penalty*per_state)
        predictions[:,1:,0] = (disagreement*(2*wins-1)).reshape(-1,len(arms))
        for position,action in enumerate(arms,1):
            seen = train[available[train,action]]
            if len(seen):
                spent = ledger[seen,action,1]-ledger[seen,0,1]
                predictions[:,position,1] = fit_ridge(x[seen],x[test],spent,80.)
        return predictions

    return estimate


def run(root):
    start = perf_counter()
    _,sources,batches,keys,labels,panel,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = panel
    cohort = REG.with_name("cohort477.jsonl")
    early,_ = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    result = evaluate(design,early,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=paired_risks(ledger,labels),
        restart_panel=(late,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    prior = root/POOLED/"AUDIT.json"
    sources[str(prior.relative_to(root))] = portable_voc.hash_file(prior)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    receipt = folder/"AUDIT.next"
    receipt.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-start,
        reference=read(prior)["pooled"],result=result,scope="Development replay. A symmetric head predicts whether "
        "two measured actions disagree in correctness on the same capped draft. A mirrored directional head "
        "predicts which wins, conditional on disagreement. The resulting expected gain is charged the old "
        "forecasted token cost. Same folds and model responses, no new inference or independent exposure."),indent=2)+"\n")
    receipt.replace(folder/"AUDIT.json")
    print(json.dumps({stage:{s:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                             for s,row in stats.items()} for stage,stats in result.items() if stage!="folds"},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
