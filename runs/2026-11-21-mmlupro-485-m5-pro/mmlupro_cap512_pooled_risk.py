"""Share corrective risk estimates across continuation actions in held development."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_native_retry_routing import MODES as NATIVE_MODES, native_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, fit_logistic, logistic_probability, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-pooled-risk-development"


def action_features(labels):
    modes = ("box","readout","guarded_readout")
    action_design = []
    for label in labels[1:]:
        action, length = label.rsplit("_",1)
        cap = int(length)
        kind = action.removeprefix("long_").removeprefix("raw_")
        action_design.append([np.log(cap/112) if cap else 0., *(kind==mode for mode in modes), cap==0])
    return np.asarray(action_design)


def shared_models(x,records,allowed,train,arms,action_design,penalty):
    issued = allowed[np.ix_(train,arms)]
    has_action = issued.any(axis=1)
    train = train[has_action]
    issued = issued[has_action]
    if not len(train):
        return None
    old = records[train,0,0].astype(bool)
    row, slot = np.nonzero(issued)
    correct = records[train[row],np.asarray(arms)[slot],0]
    observations = np.c_[x[train[row]], action_design[slot]]
    old_repeat = old[row]
    # Match the effective per-eligible-state regularization of a separate fit.
    effective_penalty = penalty*len(row)/len(train)
    base = fit_logistic(x[train],old,penalty)
    helps = fit_logistic(observations[~old_repeat],correct[~old_repeat],effective_penalty)
    harms = fit_logistic(observations[old_repeat],1-correct[old_repeat],effective_penalty)
    return base,helps,harms


def continuation_risks(records, labels):
    """Use shared draft slopes and cap/mode indicators with separate action costs."""
    action_design = action_features(labels)

    def estimate(x, train, test, allowed, arms, penalty):
        assert len(action_design) == len(arms)
        scores = np.zeros((len(test),1+len(arms),2))
        fitted = shared_models(x,records,allowed,train,arms,action_design,penalty)
        if fitted is None:
            return scores
        base,helps_model,harms_model = fitted
        old_prob = logistic_probability(base,x[test])
        full = np.c_[np.repeat(x[test],len(arms),axis=0), np.tile(action_design,(len(test),1))]
        helps = logistic_probability(helps_model,full)
        harms = logistic_probability(harms_model,full)
        scores[:,1:,0] = (1-old_prob[:,None])*helps.reshape(-1,len(arms))-old_prob[:,None]*harms.reshape(-1,len(arms))
        for i,action in enumerate(arms):
            seen = train[allowed[train,action]]
            if len(seen):
                delta = records[seen,action,1] - records[seen,0,1]
                scores[:,i+1,1] = fit_ridge(x[seen],x[test],delta,80.)
        return scores

    return estimate


def run(root, add_native=False):
    start = perf_counter()
    prior,sources,batches,keys,labels,values,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = values
    actions = (*labels,*INDEPENDENT)
    if add_native:
        ledger,allowed,*_ = native_panel(root,sources,batches,keys,labels,ledger,allowed)
        actions += NATIVE_MODES
    cohort = REG.with_name("cohort477.jsonl")
    late,_ = add_categories(design,keys,cohort)
    early,_ = add_categories(raw,keys,cohort)
    report = evaluate(design,early,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(late,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=actions,continuation_labels=labels)
    control = prior/"AUDIT.json"
    sources[str(control.relative_to(root))] = portable_voc.hash_file(control)
    output = root/(NAME.removesuffix("-development")+"-native-development" if add_native else NAME)
    if add_native:
        expected = read(root/NAME/"AUDIT.json")["pooled"]["continuation_only"]
        for seed, row in report["continuation_only"].items():
            assert all(row[k] == expected[str(seed)][k] for k in ("correct","generated","submitted"))
            assert all(row["actions"][action] == expected[str(seed)]["actions"][action] for action in labels)
    output.mkdir(exist_ok=True)
    next_file = output/"AUDIT.next"
    next_file.write_text(json.dumps(dict(states=len(keys),batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-start,
        separate=read(control)["with_conditional_risk_at_both_stages"],pooled=report,include_native_retry=add_native,
        scope="Development only, both seeds kept in the same outer group. The continuation risk shares draft "
        "coefficients across caps and modes. Action-specific token forecasts and uncapped risk model fixed in form. "
        "Fitting and price selection take place within training groups. Prior physical branch measurements "
        "are reused; this audit records no new inference or full online timings."),indent=2)+"\n")
    next_file.replace(output/"AUDIT.json")
    print(json.dumps(report["residual_correction"],indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--native" in sys.argv[2:])
