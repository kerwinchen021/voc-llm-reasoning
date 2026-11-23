"""Measure generated-token forecast error on the exposed 477-question panel."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_frozen_gate import predict
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_pooled_freeze import RAW_NAME
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_retry_risk import add_categories
from mmlupro_route_confirmation import REG, SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-forecast-development"


def delta_cost(gate, action, observed):
    if action==gate["original"]:
        return 0.
    cost = gate["actions"][action]["cost"]
    return float(cost["weight"][0]+((observed-cost["center"])/cost["scale"]) @ cost["weight"][1:])


def wape(estimated, observed):
    denominator = observed.sum()
    if denominator<=0:
        return None
    return float(100*np.abs(estimated-observed).sum()/denominator)


def run(root):
    start = perf_counter()
    acquisition = read(root/RAW/"ACQUISITION.json")
    sources,batches,keys,labels,values,_ = load_raw_panel(root,acquisition)
    design,raw,ledger,allowed,_,folds,seeds = values
    names = (*labels,*INDEPENDENT)
    index = {name:j for j,name in enumerate(names)}
    cohort = REG.with_name("cohort477.jsonl")
    early,categories = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    records = {row["id"]:row for row in map(json.loads,cohort.read_text().splitlines())}
    subject = [records[key] for key,_ in keys]
    question = np.vstack([features(row) for row in subject])
    exported = root/RAW_NAME
    audit = read(exported/"AUDIT.json")
    receipt,models = exported/"HELD_DEV_DECISIONS.jsonl",exported/"HELD_FOLD_WEIGHTS.json"
    for path in (receipt,models):
        assert portable_voc.hash_file(path)==audit["products"][path.name]
        sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    weights = read(models)
    assert categories==weights["categories"]
    held = {(r["id"],r["seed"]):r for r in map(json.loads,receipt.read_text().splitlines())}
    panel = root/FRONTIER
    answers = {}
    for filename,h in read(panel/"AUDIT.json")["batches"].items():
        path = panel/"batches"/filename
        assert portable_voc.hash_file(path)==h
        batch = read(path)
        answers.update({(row["id"],batch["seed"]):row for row in batch["arms"]["512"]["rows"]})
    assert set(answers)==set(held)==set(keys)
    states = [answers[key] for key in keys]
    capped = allowed[:,1]
    assert int(capped.sum())==151
    paid = np.array([row["ledger"]["prefix"]+row["ledger"]["answer"] if cap else row["output_tokens"]
                     for row,cap in zip(states,capped,strict=True)])
    fallback_cost = ledger[:,0,1]-paid
    assert (fallback_cost>=0).all() and not fallback_cost[~capped].any()
    question_only = np.zeros(len(keys))
    action_mean = np.zeros(len(keys))
    at_checkpoint = np.zeros(len(keys))
    actual = np.zeros(len(keys))
    changed = np.zeros(len(keys),dtype=bool)
    for fold in np.unique(folds):
        test = folds==fold
        checkpoint = weights["folds"][str(fold)]
        actions = []
        # Use the same outer-fold checkpoint to recover training targets. A training item's own
        # outer-fold decision could otherwise incorporate labels from the current test fold.
        for i,row in enumerate(states):
            visible = {"answer":row["answer"]} if capped[i] else row
            available = frozenset(name for j,name in enumerate(names) if allowed[i,j])
            actions.append(predict(checkpoint,categories,subject[i],visible,available))
        measured = ledger[np.arange(len(keys)),[index[a] for a in actions],1]
        question_only[test] = np.maximum(1.,fit_ridge(question[~test],question[test],measured[~test],80.))
        recovery_train = ~test & capped
        recovery_test = test & capped
        forecast = dict(zip(np.flatnonzero(recovery_test),fit_ridge(
            early[recovery_train],early[recovery_test],fallback_cost[recovery_train],80.),strict=True))
        for i in np.flatnonzero(test):
            chosen = held[keys[i]]
            action = actions[i]
            assert (chosen["fold"],chosen["action"],chosen["generated"])==(fold,action,measured[i])
            changed[i] = index[action]!=0
            stage = "continuation" if capped[i] else "restart"
            learned = delta_cost(checkpoint[stage],action,early[i] if capped[i] else late[i])
            at_checkpoint[i] = paid[i]+max(0.,forecast.get(i,0.)+learned)
            arm = index[action]
            similar = ~test & (capped==capped[i]) & allowed[:,arm]
            assert similar.any()
            action_mean[i] = (ledger[similar,arm,1]-paid[similar]).mean()
            actual[i] = measured[i]
    assert (actual>=paid).all()
    by_seed = {}
    for seed in SEEDS:
        own = seeds==seed
        parts = {"capped_before_recovery":own & capped,
                 "capped_nondefault_action":own & capped & changed,
                 "uncapped_paid_retries":own & ~capped & changed}
        by_seed[seed] = {name:dict(n=int(use.sum()),observed_generated=int(actual[use].sum()),
            observed_remaining=int((actual[use]-paid[use]).sum()),question_only_wape_pct=wape(question_only[use],actual[use]),
            checkpoint_total_wape_pct=wape(at_checkpoint[use],actual[use]),
            action_mean_remaining_wape_pct=wape(action_mean[use],actual[use]-paid[use]),
            checkpoint_remaining_wape_pct=wape(at_checkpoint[use]-paid[use],actual[use]-paid[use]))
            for name,use in parts.items()}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-start,by_seed=by_seed,
        scope="Development forecasts scored against physically recorded action costs. Each fold uses its own "
        "held-policy weights and training-only targets. The checkpoint estimate includes tokens already "
        "paid, a training-fold model of any unpaid fallback, and the selected action's frozen signed cost "
        "forecast. The action-mean comparison uses training costs for the selected action and same checkpoint "
        "without draft features. The late-stage table shows only states with a new action. Independent outcomes were not read."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps(by_seed,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
