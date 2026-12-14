"""Measure the limits of a shared author-category policy across both development panels."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp

from mmlupro_cap320_measured_routing import acquire_table
from mmlupro_cap512_batch_budget_envelope import held_477
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_action_headroom import ACTIONS,data_477,data_485
import portable_voc


NAME = "mmlupro-prompt-topic-envelope-development"
LABELS = ("late_512","stop_384","stop_320")


def panel(root,study,late):
    provider = data_477 if study=="477" else data_485
    sources,keys,ledger,_,original,seeds = provider(root)
    stamp,earlier,*_ = acquire_table(root,study,keys)
    sources.update(stamp)
    _,questions,_,batches = controls(root,study)
    raw_cost = {}
    for _,ids,seed,_,long,_ in batches:
        for key,row in zip(ids,long["rows"],strict=True):
            assert (key,seed)==(row["id"],row["seed"])
            raw_cost[key,seed] = len(row["state"]["reasoning"])+len((row["answer"] or {}).get("token_ids",[]))
    assert set(raw_cost)==set(keys)
    fixed = ledger[:,ACTIONS.index("readout_384")]
    if late is None:
        later = fixed.copy()
        later[:,1] = [raw_cost[k] for k in keys]
        # No later accuracy or submitted-input outcome is available in this panel.
        later[:,[0,2]] = 0
    else:
        later = np.asarray([late[k] for k in keys])
    return sources,np.asarray([questions[qid]["category"] for qid,_ in keys]),seeds,np.stack(
        (later,fixed,earlier),axis=1),original


def solve(panels,categories,labels,guard):
    n,arms = len(categories),len(labels)
    budget_rows,limit,accuracy_rows,original = [],[],[],{}
    for design,seeds,outcome,baseline in panels:
        for seed in sorted(map(int,set(seeds))):
            subset = seeds==seed
            controls = baseline[subset].sum(axis=0)
            cost_by_category = np.asarray([outcome[subset&(design==group)].sum(axis=0) for group in categories])
            budget_rows.append(cost_by_category[:,:,1].ravel())
            limit.append(int(controls[1])//2)
            if seed in (103303,103307):
                accuracy_rows.append(cost_by_category[:,:,0].ravel())
            original[seed] = controls
    # The final variable is the worst change in correct count on 477.
    fixed = np.kron(np.eye(n),np.ones((1,arms)))
    necessary = [LinearConstraint(np.c_[fixed,np.zeros(n)],1,1),
        LinearConstraint(np.c_[budget_rows,np.zeros(len(limit))],-np.inf,limit),
        LinearConstraint(np.c_[accuracy_rows,-np.ones(len(accuracy_rows))],
                         [original[s][0] for s in (103303,103307)],np.inf)]
    allowed = np.ones((n,arms))
    if guard:
        familiar = set(panels[0][0])
        for i,name in enumerate(categories):
            if name not in familiar:
                allowed[i,0] = 0
    result = milp(np.r_[np.zeros(n*arms),-1.],integrality=np.ones(n*arms+1),
        bounds=Bounds(np.r_[np.zeros(n*arms),-477],np.r_[allowed.ravel(),477]),constraints=necessary)
    assert result.success,result.message
    path = result.x[:-1].reshape(n,arms).argmax(axis=1)
    select = {name:labels[j] for name,j in zip(categories,path,strict=True)}
    report = {}
    for design,seeds,outcomes,baseline in panels:
        positions = {q:i for i,q in enumerate(categories)}
        arms_by_row = np.asarray([path[positions[q]] for q in design])
        selected = outcomes[np.arange(len(design)),arms_by_row]
        for seed in sorted(map(int,set(seeds))):
            mask = seeds==seed
            hits,generated,submitted = map(int,selected[mask].sum(axis=0))
            old,old_gen,old_total = map(int,baseline[mask].sum(axis=0))
            assert generated*2<=old_gen
            if seed in (103303,103307):
                report[seed] = dict(correct=hits,original_correct=old,generated=int(generated),
                    generated_saving_pct=100*(1-generated/old_gen),
                    total_saving_pct=100*(1-(generated+submitted)/old_total))
            else:
                report[seed] = dict(min_generated=generated,upper_generation_saving_pct=100*(1-generated/old_gen))
    assert min(report[s]["correct"]-report[s]["original_correct"] for s in (103303,103307))==round(result.x[-1])
    return dict(upper_worst_correct_gain=int(round(result.x[-1])),policy=select,by_seed=report)


def run(root):
    sources,late = held_477(root)
    tables = []
    for name,outcomes in (("477",late),("485",None)):
        proof,*values = panel(root,name,outcomes)
        sources.update(proof)
        tables.append(values)
    topics = sorted(set(np.concatenate([p[0] for p in tables])))
    results = {}
    for width in (2,3):
        for reserved in (False,True):
            entries = [(q,s,v[:,:width],ref) for q,s,v,ref in tables]
            results[f"{'all_caps' if width==3 else 'no_320'}_{'unseen_topic_short' if reserved else 'unrestricted'}"] = solve(
                entries,topics,LABELS[:width],reserved)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=results,sources=sources,runner=portable_voc.hash_file(Path(__file__)),
        scope="Hindsight over exposed development panels. Force every question of one author topic "
        "to use the same initial cap in both cohorts and seeds. Enforce actual 477 generation "
        "and only the optimistic raw-draft cost bound on 485. Optimize worst 477 seed accuracy. "
        "A feasible bound is not a deployable rule or a measurement of 485 accuracy."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for name,report in results.items():
        print(name,report["upper_worst_correct_gain"],report["by_seed"])


if __name__=="__main__":
    run(Path(sys.argv[1]))
