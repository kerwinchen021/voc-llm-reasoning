"""Export and verify the held-group policies without loading labels at prediction time."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from mmlupro_cap512_joint_routing import INDEPENDENT, decision_features
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, fit_logistic, logistic_probability, separate_risks
from mmlupro_route_confirmation import REG, SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-frozen-gate-development"


def cost_coefficients(x, cost):
    center, scale = x.mean(axis=0),np.maximum(x.std(axis=0),1e-7)
    train = np.column_stack((np.ones(len(x)), (x-center)/scale))
    regularization = np.eye(train.shape[1])*80.
    regularization[0,0] = 0
    weight = solve(train.T @ train + regularization,train.T @ cost,assume_a="pos")
    return dict(center=center.tolist(),scale=scale.tolist(),weight=weight.tolist())


def fit_gate(x, ledger, available, train, names, actions, settings):
    price = settings["price"]
    models = {}
    if price is not None:
        for action in actions:
            seen = train[available[train,action]]
            if not len(seen):
                continue
            old = ledger[seen,0,0].astype(bool)
            new = ledger[seen,action,0]
            observed = x[seen]
            penalty = settings["penalty"]
            models[names[action]] = dict(base=fit_logistic(observed,old,penalty),
                corrects=fit_logistic(observed[~old],new[~old],penalty),
                regresses=fit_logistic(observed[old],1-new[old],penalty),
                cost=cost_coefficients(observed,ledger[seen,action,1]-ledger[seen,0,1]))
    return dict(original=names[0],width=x.shape[1],settings=settings,actions=models)


def select(gate, features, action_names):
    """Choose an action from what is available at this checkpoint."""
    winner, utility = gate["original"],0.
    x = np.asarray(features,dtype=float)[None,:]
    assert x.shape == (1,gate["width"]) and np.isfinite(x).all()
    for name, model in gate["actions"].items():
        if name not in action_names:
            continue
        old = logistic_probability(model["base"],x)[0]
        recover = logistic_probability(model["corrects"],x)[0]
        regress = logistic_probability(model["regresses"],x)[0]
        cost = model["cost"]
        projected = np.column_stack((np.ones(len(x)),(x-cost["center"])/cost["scale"])) @ cost["weight"]
        advantage = (1-old)*recover-old*regress-gate["settings"]["price"]*projected[0]
        if advantage>utility:
            winner,utility = name,advantage
    return winner


def predict(checkpoint, names, subject, row, action_names):
    """Accept the raw draft at cap, otherwise accept the paid recovered answer."""
    capped = (row["answer"] or {}).get("finish_reason") == "length"
    early,late = decision_features(subject,row,capped)
    observed = np.r_[early if capped else late, [subject["category"] == name for name in names]]
    gate = checkpoint["continuation" if capped else "restart"]
    return select(gate,observed,action_names)


def run(root):
    began = perf_counter()
    folder,sources,batches,keys,labels,values,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = values
    names = (*labels,*INDEPENDENT)
    cohort = REG.with_name("cohort477.jsonl")
    augmented,categories = add_categories(design,keys,cohort)
    capped,_ = add_categories(raw,keys,cohort)
    predictor = separate_risks(ledger[:,0,0],True)
    trace = {}
    report = evaluate(design,capped,ledger,allowed,original,folds,seeds,None,
        restart_panel=(augmented,ledger,allowed),restart_predictor=predictor,restart_penalties=PENALTIES,
        continuation_predictor=predictor,continuation_penalties=PENALTIES,
        actions=names,continuation_labels=labels,replay_trace=trace)
    baseline = folder/"AUDIT.json"
    expected = read(baseline)["with_conditional_risk_at_both_stages"]
    assert json.loads(json.dumps(report)) == expected

    weights = {}
    for fold,settings in report["folds"].items():
        train = np.flatnonzero(folds!=fold)
        weights[fold] = dict(
            continuation=fit_gate(capped,ledger,allowed,train,names,range(1,len(labels)),settings["continuation"]),
            restart=fit_gate(augmented,ledger,allowed,train,names,range(len(labels),len(names)),settings["restart"]),
            training_roster_sha256=sha256(json.dumps([keys[i] for i in train]).encode()).hexdigest())

    output = root/NAME
    output.mkdir(exist_ok=True)
    candidate = output/"HELD_FOLD_WEIGHTS.next"
    candidate.write_text(json.dumps(dict(schema=1,scope="development held folds only",categories=categories,
        model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,cohort_sha256=portable_voc.hash_file(cohort),folds=weights),
        indent=2)+"\n")
    frozen = read(candidate)
    inferred = []
    timing = dict.fromkeys(SEEDS,0.)
    subjects = {item["id"]:item for item in map(json.loads,cohort.read_text().splitlines())}
    index = {key:i for i,key in enumerate(keys)}
    base = root/"mmlupro-budget-frontier-live"
    raw_sources = read(base/"AUDIT.json")["batches"]
    for name,digest in sorted(raw_sources.items()):
        path = base/"batches"/name
        assert portable_voc.hash_file(path) == digest
        batch = read(path)
        seed = batch["seed"]
        for row in batch["arms"]["512"]["rows"]:
            key = (row["id"],seed)
            i = index[key]
            controls = frozenset(name for j,name in enumerate(names) if allowed[i,j])
            checkpoint = frozen["folds"][str(folds[i])]
            # A capped live decision cannot see the recorded fallback answer.
            observed = {"answer":row["answer"]} if row["answer"]["finish_reason"] == "length" else row
            start = perf_counter()
            action = predict(checkpoint,frozen["categories"],subjects[key[0]],observed,controls)
            timing[seed] += perf_counter()-start
            assert names[trace["combined"][i]] == action,(key,action,names[trace["combined"][i]])
            inferred.append(dict(id=key[0],seed=seed,fold=int(folds[i]),action=action,
                generated=int(ledger[i,names.index(action),1]),submitted=int(ledger[i,names.index(action),2])))
    assert len(inferred) == len(keys) == 954
    target = output/"HELD_FOLD_WEIGHTS.json"
    candidate.replace(target)
    decisions = output/"DEVELOPMENT_DECISIONS.jsonl"
    decisions.write_text("".join(json.dumps(row)+"\n" for row in inferred))
    sources[str(baseline.relative_to(root))] = portable_voc.hash_file(baseline)
    receipt = dict(states=len(inferred),batches=batches,sources=sources,runner_sha256=portable_voc.hash_file(Path(__file__)),
        frozen_weights_sha256=portable_voc.hash_file(target),decisions_sha256=portable_voc.hash_file(decisions),
        cpu_router_seconds_by_seed=timing,wall_seconds=perf_counter()-began,existing_held_results=report,
        scope="Frozen per-fold policies predict only from features and feasible actions. All 954 decisions match the "
        "prior replay exactly after JSON round-trip. Capped inference receives no fallback answer. CPU timing covers "
        "only feature extraction and single-state policy inference, excluding model requests and all disk I/O. "
        "The exported folds are for development replay, not a single registered policy for independent evaluation.")
    (output/"AUDIT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(dict(states=len(inferred),timing=timing,weight_bytes=target.stat().st_size),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
