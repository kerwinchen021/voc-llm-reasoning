"""Allocate predictable continuation tokens within a physical batch."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer,early_risks
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_near_cap_readout import CAPS
from mmlupro_near_cap_routing import load_near
import portable_voc


NAME = "mmlupro-early-exit-token-allocation-development"
ALLOWANCES = (None,8,16,24,32,48,64,96)


@lru_cache(maxsize=None)
def sets(n):
    assert 0<n<=8
    return np.asarray((np.arange(1<<n)[:,None]>>np.arange(n))&1,dtype=np.float64)


def allocate(early_to_late,late,groups,capped,per_item,price):
    """Select the highest-value set of continuations that fit the estimated budget."""
    assert early_to_late.shape==(len(late),2)
    assert np.isfinite(early_to_late).all() and per_item>=0
    extra_cost = np.maximum(1.,-early_to_late[:,1])
    benefit = -early_to_late[:,0]-(price or 0.)*extra_cost
    eligible_gain = capped & (benefit>1e-12)
    chosen = late.copy()
    chosen[capped] = EARLY
    for group in np.unique(groups[eligible_gain]):
        in_group = groups==group
        eligible = np.flatnonzero(in_group&eligible_gain)
        budget = per_item*int(in_group.sum())
        if extra_cost[eligible].sum()<=budget:
            chosen[eligible] = late[eligible]
            continue
        combinations = sets(len(eligible))
        spent = combinations@extra_cost[eligible]
        advantages = combinations@benefit[eligible]
        feasible = spent<=budget
        assert feasible[0]
        best_gain = advantages[feasible].max()
        best = np.flatnonzero(feasible&(advantages==best_gain))
        winner = best[spent[best].argmin()]
        continuing = eligible[combinations[winner].astype(bool)]
        chosen[continuing] = late[continuing]
        assert extra_cost[continuing].sum()<=budget
    return chosen


def run(root,older):
    categories,initial = load(root)
    checkpoints = (320,384) if older else CAPS
    results,sources = {},{}
    for cap in checkpoints:
        raw = rebase_checkpoint(root,initial,len(categories)) if cap==320 else initial
        actions,panels = incorporate(root,raw)
        panels["485"] = complete_transfer(root,panels["485"])
        if cap in CAPS:
            panels = {study:load_near(root,panel,study,cap,len(categories)) for study,panel in panels.items()}
        labels = (*actions[:EARLY],f"readout_{cap}",*actions[EARLY+1:])
        _,visible = contextualize(panels)
        for panel in panels.values():
            sources.update(panel.sources)
        results[cap] = {}
        for context,scope in (("477",{"477":visible["477"]}),("joint",visible)):
            results[cap][context] = {}
            for mode,predictor in (("linear",None),("conditional",early_risks)):
                baseline = fit_route(scope,512,labels,late_predictor=continuation_risks,early_predictor=predictor)
                allocated = fit_route(scope,512,labels,late_predictor=continuation_risks,early_predictor=predictor,
                    quotas=ALLOWANCES,early_allocator=allocate)
                results[cap][context][mode] = dict(baseline=baseline,allocated=allocated)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    path = folder/("EARLIER_CAPS.json" if older else "AUDIT.json")
    staged = path.with_suffix(".next")
    staged.write_text(json.dumps(dict(results=results,sources=sources,allowances=ALLOWANCES,
        runner=portable_voc.hash_file(Path(__file__)),route=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),
        scope="Exposed development replay. Allocate continuation at the first checkpoint based on "
        "expected paired gain and expected additional generated tokens. The allowance is per "
        "physical batch item and selected entirely within the nested training folds. An exact "
        "knapsack funds the highest estimated benefit. The evaluation uses actual generated "
        "and submitted tokens, which can exceed the predicted allocation. "
        "No independent inference or end-to-end timing."),indent=2)+"\n")
    staged.replace(path)
    for cap,panels in results.items():
        for context,algorithms in panels.items():
            for model,report in algorithms.items():
                for tag,summary in report.items():
                    print(cap,context,model,tag,{s:(v["correct"],round(v["generated_saving_pct"],3),
                        round(v["total_saving_pct"],3),v["passes"]) for s,v in summary["by_seed"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--earlier-caps",action="store_true")
    args = parser.parse_args()
    run(args.root,args.earlier_caps)
