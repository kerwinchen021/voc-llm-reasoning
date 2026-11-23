"""Evaluate per-batch limits on issued long continuations using only development receipts."""

from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume import LIMIT
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
import mmlupro_cap512_residual_routing
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-long-quota-development"


def limit_batch(utility, long_actions, quota):
    """Keep long actions with the largest advantage over the best other action."""
    best = np.argmax(utility,axis=1)
    promoted = np.flatnonzero(long_actions[best])
    if len(promoted)<=quota:
        return best
    alternative = np.argmax(np.where(long_actions,-np.inf,utility[promoted]),axis=1)
    advantage = utility[promoted,best[promoted]]-utility[promoted,alternative]
    demoted = np.argsort(-advantage,kind="stable")[quota:]
    best[promoted[demoted]] = alternative[demoted]
    return best


def physical_batches(root, receipts, keys, folds):
    lookup = {key:i for i,key in enumerate(keys)}
    groups = np.full(len(keys),-1)
    for batch_id,(name,digest) in enumerate(sorted(receipts.items())):
        path = root/RAW/"batches"/name
        assert portable_voc.hash_file(path)==digest
        block = read(path)
        rows = [lookup[key,block["seed"]] for key in block["ids"]]
        assert len(set(rows))==len(rows) and len(np.unique(folds[rows]))==1
        assert (groups[rows]==-1).all()
        groups[rows] = batch_id
    assert (groups>=0).all()
    return groups


def selector_for(groups, long_actions, quota):
    def select(utility, ids):
        chosen = np.argmax(utility,axis=1)
        batch = groups[ids]
        active,counts = np.unique(batch[long_actions[chosen]],return_counts=True)
        for key in active[counts>quota]:
            rows = batch==key
            chosen[rows] = limit_batch(utility[rows],long_actions,quota)
        return chosen
    return select


def run(root):
    start = perf_counter()
    raw = root/RAW
    receipt = read(raw/"ACQUISITION.json")
    sources,batches,keys,labels,panel,_ = load_raw_panel(root,receipt)
    design,early,ledger,allowed,original,folds,seeds = panel
    groups = physical_batches(root,receipt["batches"],keys,folds)
    long_actions = np.array([name.endswith(f"_{LIMIT}") and name.startswith("long_") for name in labels])
    assert long_actions.sum()==3
    topic = REG.with_name("cohort477.jsonl")
    x,_ = add_categories(early,keys,topic)
    late,_ = add_categories(design,keys,topic)
    continuation = continuation_risks(ledger,labels)
    restart = separate_risks(ledger[:,0,0],True)
    results = {}
    for quota in (None, 0, 1, 2, 3):
        trace = {}
        report = evaluate(design,x,ledger,allowed,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation,
            restart_panel=(late,ledger,allowed),restart_predictor=restart,restart_penalties=PENALTIES,
            actions=(*labels,*INDEPENDENT),continuation_labels=labels,replay_trace=trace,
            continuation_selector=None if quota is None else selector_for(groups,long_actions,quota))
        slots = np.bincount(groups[long_actions[trace["continuation"]]],minlength=batches)
        assert quota is None or slots.max()<=quota
        key = "unrestricted" if quota is None else str(quota)
        results[key] = dict(max_long_per_batch=quota,long_requests=int(slots.sum()),
            batches_by_long_requests=dict(sorted(Counter(map(int,slots)).items())),result=report)
    path = raw/"AUDIT.json"
    sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    assert json.loads(json.dumps(results["unrestricted"]["result"]))==read(path)["result"]
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),physical_batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        evaluator_sha256=portable_voc.hash_file(Path(mmlupro_cap512_residual_routing.__file__)),
        seconds=perf_counter()-start,results=results,
        scope="Previously exposed 477 questions only. Each limit applies to one real eight-question "
        "batch for one seed. Short final batches use the same limit. Within a batch the capped draft "
        "scores are available before any continuation is issued. The constraint runs in inner "
        "calibration and held selection. No independent inference or new end-to-end timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({name:dict(requests=value["long_requests"],
        by_seed={seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                 for seed,row in value["result"]["residual_correction"].items()})
        for name,value in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
