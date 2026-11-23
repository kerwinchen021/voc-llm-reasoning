"""Average separately trained and shared risk estimates before selecting a continuation."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_risk import NAME as POOLED, continuation_risks
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-risk-ensemble-development"


def average_risks(ledger, labels):
    shared = continuation_risks(ledger,labels)
    separate = separate_risks(ledger[:,0,0],True)

    def forecast(x, train, held, allowed, arms, penalty):
        combined = shared(x,train,held,allowed,arms,penalty)
        for j,arm in enumerate(arms,1):
            observed = train[allowed[train,arm]]
            if len(observed):
                target = ledger[observed,arm,:2]-ledger[observed,0,:2]
                private_estimate = separate(x,observed,held,target,penalty)
                combined[:,j,0] = (combined[:,j,0]+private_estimate[:,0])/2
        return combined

    return forecast


def run(root):
    began = perf_counter()
    _,sources,batches,keys,labels,panel,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = panel
    cohort = REG.with_name("cohort477.jsonl")
    early,_ = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    result = evaluate(design,early,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=average_risks(ledger,labels),
        restart_panel=(late,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=(*labels,*INDEPENDENT),continuation_labels=labels)
    old = root/POOLED/"AUDIT.json"
    sources[str(old.relative_to(root))] = portable_voc.hash_file(old)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-began,
        reference=read(old)["pooled"],result=result,scope="Exposed development only. Use the fixed 50/50 mean "
        "of action-specific and cross-action continuation risk estimates. Retain per-action output cost, "
        "same draft features, and nested price calibration. Both seeds stay in the same group. "
        "No new model executions."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({k:{s:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                        for s,row in stats.items()} for k,stats in result.items() if k!="folds"},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
