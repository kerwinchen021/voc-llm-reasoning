"""Measure inexpensive continuation sets and conservative calibration on exposed data."""

import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-planning-margin-development"


def run(root):
    began = perf_counter()
    raw = root/RAW
    captured = read(raw/"ACQUISITION.json")
    sources,batches,keys,labels,panel,_ = load_raw_panel(root,captured)
    design,early,ledger,allowed,original,folds,seeds = panel
    topics = REG.with_name("cohort477.jsonl")
    x,_ = add_categories(early,keys,topics)
    late,_ = add_categories(design,keys,topics)
    actions = (*labels,*INDEPENDENT)
    retry = separate_risks(ledger[:,0,0],True)
    setups = (("frozen_development_reference",512,50),("up_to_224",224,50),("up_to_112",112,50),
              ("up_to_224_with_margin",224,48),("all_with_margin",512,48))
    results = {}
    for name,max_continue,planning_limit in setups:
        eligible = allowed.copy()
        for i,action in enumerate(labels[1:],1):
            if int(action.rsplit("_",1)[-1])>max_continue:
                eligible[:,i] = False
        report = evaluate(design,x,ledger,eligible,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
            restart_panel=(late,ledger,eligible),restart_predictor=retry,restart_penalties=PENALTIES,
            actions=actions,continuation_labels=labels,planning_generation_pct=planning_limit)
        results[name] = dict(max_continuation=max_continue,planning_generation_pct=planning_limit,result=report)
    path = raw/"AUDIT.json"
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    assert json.loads(json.dumps(results["frozen_development_reference"]["result"]))==read(path)["result"]
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-began,results=results,
        scope="Exposed 477 development questions. Exclude expensive continuation branches or reserve extra "
        "generation margin only in inner calibration. Score all held folds against the real Original70 "
        "denominators and original 50% evaluation target. The independent 847 outcomes are not opened."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({case:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                            for seed,row in value["result"]["residual_correction"].items()}
                      for case,value in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
