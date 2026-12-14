"""Re-evaluate whether to adopt an already-paid retry with held-batch training."""

from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_bounded_correction import proposal
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_freeze import NAME as FROZEN
from mmlupro_cap512_retry_risk import add_categories
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_two_stage_correction import text_evidence
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import numeric_value
import portable_voc


NAME = "mmlupro-cap512-retry-acceptance-development"
RETRIES = ("restart_short","blind_readout_224")
PENALTY = 160.


def observed_features(frontier_row, offered, trial, name):
    incumbent = proposal(frontier_row["accepted"],offered)
    if name == "restart_short":
        value,margin = trial["choice"],trial.get("margin",0.)
        generated = trial["generated"]
        direct = "margin" not in trial
        features = text_evidence(trial["text"],value)
    else:
        direct = trial["direct_choice"] is not None
        readout = trial.get("readout",{})
        value,margin = trial["direct_choice"] or readout["choice"],readout.get("margin",0.)
        generated = trial["generated"]+readout.get("generated",0)
        features = []
    first = float(numeric_value(incumbent)) if incumbent else 0.
    second = float(numeric_value(value))
    changed = incumbent is None or numeric_value(incumbent)!=numeric_value(value)
    return (changed,[*features,incumbent is None,generated,direct,margin,
                     abs(first-second)/max(1.,abs(first),abs(second))])


def run(root):
    begin = perf_counter()
    receipts = {}
    _,sources,batches,keys,labels,values,*_ = load_panel_with_long_resume(root,matched_retry_receipts=receipts)
    design,_,ledger,allowed,original,folds,seeds = values
    names = (*labels,*INDEPENDENT)
    cohort = REG.with_name("cohort477.jsonl")
    questions = {r["id"]:r["question"] for r in map(json.loads,cohort.read_text().splitlines())}
    augmented,_ = add_categories(design,keys,cohort)
    path = root/FROZEN/"HELD_DEV_DECISIONS.jsonl"
    evidence = read(root/FROZEN/"AUDIT.json")
    assert evidence["products"][path.name]==portable_voc.hash_file(path)
    choices = {(r["id"],r["seed"]):r for r in map(json.loads,path.read_text().splitlines())}
    assert set(choices)==set(keys) and all(choices[key]["fold"]==fold for key,fold in zip(keys,folds,strict=True))
    chosen = np.asarray([names.index(choices[key]["action"]) for key in keys])
    current = ledger[np.arange(len(keys)),chosen]
    adjusted = current.copy()
    front = root/FRONTIER
    reads = {}
    for name,h in read(front/"AUDIT.json")["batches"].items():
        p = front/"batches"/name
        assert portable_voc.hash_file(p)==h
        block = read(p)
        for row in block["arms"]["512"]["rows"]:
            reads[row["id"],block["seed"]] = row
    details = {seed:Counter() for seed in SEEDS}
    for receipt_index,name in enumerate(RETRIES):
        arm = names.index(name)
        pool,design_step = [],[]
        for i,key in enumerate(keys):
            if not allowed[i,arm]:
                continue
            trial = receipts[key][receipt_index]
            changed,derived = observed_features(reads[key],options(questions[key[0]]),trial,name)
            if not changed:
                continue
            pool.append(i)
            design_step.append(np.r_[augmented[i],derived])
        indices = np.asarray(pool)
        predictors = np.asarray(design_step)
        gain = ledger[indices,arm,0]-ledger[indices,0,0]
        for fold in np.unique(folds):
            fit = folds[indices]!=fold
            held = (folds[indices]==fold)&(chosen[indices]==arm)
            if not held.any():
                continue
            predicted = fit_ridge(predictors[fit],predictors[held],gain[fit],PENALTY)
            reject = indices[held][predicted<=0]
            adjusted[reject,0] = ledger[reject,0,0]
            for i in reject:
                details[seeds[i]].update({name+"_rejected":1,"restored_correct":int(adjusted[i,0]>current[i,0]),
                                          "forwent_correction":int(adjusted[i,0]<current[i,0])})

    result = {}
    for seed in SEEDS:
        use = seeds==seed
        new,cost,submitted = map(int,adjusted[use].sum(axis=0))
        old,gen,total = original[use].sum(axis=0)
        expected = evidence["held_scoring"][str(seed)]
        assert np.array_equal(current[use].sum(axis=0),[expected["correct"],expected["generated"],expected["submitted"]])
        result[seed] = dict(n=int(use.sum()),correct=new,original_correct=int(old),
            delta_pp=float(100*(new-old)/use.sum()),generated_saving_pct=float(100*(1-cost/gen)),
            total_saving_pct=float(100*(1-(cost+submitted)/total)),details=details[seed])
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    out = root/NAME
    out.mkdir(exist_ok=True)
    staged = out/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,seconds=perf_counter()-begin,
        runner_sha256=portable_voc.hash_file(Path(__file__)),penalty=PENALTY,held_scoring=result,
        scope="Reuse the existing held-fold action requests exactly. Train a new acceptance rule only on"
        " other batch groups, using features available after generation. On rejection keep the earlier"
        " answer, charge all the same tokens, and do not reselect the branch. Exposed development only."),
        indent=2)+"\n")
    staged.replace(out/"AUDIT.json")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
