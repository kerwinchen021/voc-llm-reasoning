"""Charge both independently measured retries and accept only numerical agreement."""

from collections import Counter, defaultdict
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
from voc_baseline.grading import numeric_value
import portable_voc


NAME = "mmlupro-cap512-agreement-routing-development"
ACTION = "agree_short_and_blind224"


def run(root):
    start = perf_counter()
    receipts = {}
    _,sources,batches,keys,labels,panel,*_ = load_panel_with_long_resume(root,matched_retry_receipts=receipts)
    design,raw,ledger,allowed,original,folds,seeds = panel
    menu = (*labels,*INDEPENDENT,ACTION)
    short,blind = (menu.index(name) for name in ("restart_short","blind_readout_224"))
    backup = ledger[:,0]
    enabled = allowed[:,short] & allowed[:,blind]
    index = {key:i for i,key in enumerate(keys)}
    assert set(receipts) == {keys[i] for i in np.flatnonzero(enabled)}
    projection = backup.copy()
    outcomes = defaultdict(Counter)
    for key,(explicit,solo) in receipts.items():
        i = index[key]
        alternate = solo["direct_choice"] or solo["readout"]["choice"]
        agree = numeric_value(explicit["choice"]) == numeric_value(alternate)
        first,second = ledger[i,short],ledger[i,blind]
        assert not agree or first[0] == second[0]
        prior = backup[i,0]
        hit = first[0] if agree else prior
        projection[i,0] = hit
        projection[i,1:] = first[1:] + second[1:] - backup[i,1:]
        outcomes[key[1]].update(states=1,agree=int(agree),improves=int(hit>prior),regresses=int(hit<prior))
    assert (projection[enabled,1:] >= backup[enabled,1:]).all()
    pooled = root/POOLED/"AUDIT.json"
    reference = read(pooled)["pooled"]
    sources[str(pooled.relative_to(root))] = portable_voc.hash_file(pooled)
    cohort = REG.with_name("cohort477.jsonl")
    late,_ = add_categories(design,keys,cohort)
    early,_ = add_categories(raw,keys,cohort)
    predictor = separate_risks(backup[:,0],True)
    results = {}
    for name, replace in (("additional_action",False),("agreement_only",True)):
        choices = np.column_stack((allowed,enabled))
        if replace:
            choices[:,[short,blind]] = False
        costs = np.concatenate((ledger,projection[:,None,:]),axis=1)
        result = evaluate(design,early,costs,choices,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
            restart_panel=(late,costs,choices),restart_predictor=predictor,
            restart_penalties=PENALTIES,actions=menu,continuation_labels=labels)
        for seed,row in result["continuation_only"].items():
            expected = reference["continuation_only"][str(seed)]
            assert all(row[k] == expected[k] for k in ("correct","generated","submitted"))
            assert all(row["actions"][a] == expected["actions"][a] for a in labels)
        results[name] = result
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-start,
        physically_paired=outcomes,reference=reference,results=results,
        scope="Paid agreement between independently generated 96-token short restart and blind 224-token "
        "solver with its own conditional readout. Both retries are charged whenever requested. On "
        "disagreement the already paid incumbent stands. Keep the pooled continuation gate fixed. "
        "The choice of when to issue a pair uses only the prior draft and training-fold data. All "
        "outputs were acquired on development questions, then recombined without new model inference."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({k:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"],row["actions"][ACTION]]
                         for seed,row in result["residual_correction"].items()} for k,result in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
