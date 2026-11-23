"""Bound the number of wrong early answers that the measured continuation menu can recover."""

import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap_action_budget_floor import compare,minimum_at_accuracy
from mmlupro_early_stop_conditional_risk import complete_transfer
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY
from mmlupro_mixed_training_data import load
from mmlupro_near_cap_readout import CAPS
from mmlupro_near_cap_routing import load_near
import portable_voc


NAME = "mmlupro-near-cap-headroom-development"


def menu(panel,names):
    later = ACTIONS.index("end_with_384_recovery")
    choice = (*names[:later],names[EARLY])
    allowed = np.column_stack((panel.eligible[:,:later]&panel.eligible[:,EARLY,None],
                                np.ones(len(panel.keys),dtype=bool)))
    outcome = np.column_stack((panel.ledger[:,:later],panel.ledger[:,EARLY,None]))
    return choice,allowed,outcome


def bounded_accuracy(records,allowed,budget):
    lowers,up = 0,len(records)
    while lowers<up:
        required = (lowers+up+1)//2
        pick,_ = minimum_at_accuracy(records,allowed,required)
        if pick is not None and int(records[np.arange(len(pick)),pick,1].sum())<=budget:
            lowers = required
        else:
            up = required-1
    return lowers


def summary(panel,names):
    labels,legal,outcomes = menu(panel,names)
    floor = compare(outcomes,legal,labels,panel.original,panel.seeds)
    by_seed = {}
    for seed in sorted(set(panel.seeds)):
        rows = panel.seeds==seed
        original = int(panel.original[rows,1].sum())
        locked = panel.ledger[rows,EARLY]
        late_correct = (outcomes[rows,:-1,0].astype(bool)&legal[rows,:-1]).any(axis=1)
        corrected = ((locked[:,0]==0) & late_correct).sum()
        tied_gen = np.where(legal[rows],outcomes[rows,:,1],np.inf)
        minimum_budget = int(tied_gen.min(axis=1).sum())
        bound = (bounded_accuracy(outcomes[rows],legal[rows],original//2)
                 if minimum_budget<=original//2 else None)
        by_seed[int(seed)] = dict(n=int(rows.sum()),fixed_correct=int(locked[:,0].sum()),
            fixed_generation_headroom=original//2-int(locked[:,1].sum()),
            fixed_generated_saving_pct=100*(1-locked[:,1].sum()/original),
            states_that_can_be_corrected_by_a_later_action=int(corrected),
            max_observed_correct_under_generation_budget=bound,minimum_at_accuracy=floor[seed])
    return by_seed


def run(root):
    topics,initial = load(root)
    data,stamps = {},{}
    for cap in (320,384,*CAPS):
        base = rebase_checkpoint(root,initial,len(topics)) if cap==320 else initial
        names,panels = incorporate(root,base)
        names = (*names[:EARLY],f"readout_{cap}",*names[EARLY+1:])
        panels["485"] = complete_transfer(root,panels["485"])
        if cap in CAPS:
            panels = {study:load_near(root,pan,study,cap,len(topics)) for study,pan in panels.items()}
        data[cap] = {study:summary(panel,names) for study,panel in panels.items()}
        for panel in panels.values():
            stamps.update(panel.sources)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=data,sources=stamps,runner=portable_voc.hash_file(Path(__file__)),
        scope="Fully paired exposed development data. All late choices are restricted to states whose "
        "draft actually reached the early cap. At 512, alternative actions still depend on whether the "
        "512 draft is capped. Each hindsight calculation knows all measured correct answers and costs. "
        "Its upper accuracy and minimum token count are limits, not learned routing results."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cap,studies in data.items():
        for cohort,by_seed in studies.items():
            print(cap,cohort,{s:(r["fixed_correct"],r["fixed_generation_headroom"],
                r["states_that_can_be_corrected_by_a_later_action"],
                r["max_observed_correct_under_generation_budget"]) for s,r in by_seed.items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
