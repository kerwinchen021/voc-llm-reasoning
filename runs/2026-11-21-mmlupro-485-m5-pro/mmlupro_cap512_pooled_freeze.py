"""Export one full-development policy and prove held-fold serialization parity."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_frozen_gate import cost_coefficients, fit_gate, predict
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_risk import NAME as POOLED, action_features, continuation_risks, shared_models
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-pooled-freeze-development"
RAW_NAME = "mmlupro-cap512-raw-freeze-development"


def fix_action(model, fixed, width):
    """Absorb fixed action indicators into the logistic intercept."""
    if "constant" in model:
        return model
    cols = np.asarray(model["columns"])
    mean,scale,weight = (np.asarray(model[field]) for field in ("center","scale","weight"))
    variable = cols<width
    appended = ~variable
    contribution = np.clip((fixed[cols[appended]-width]-mean[appended])/scale[appended],-6,6)
    intercept = weight[0]+contribution @ weight[1:][appended]
    return dict(columns=cols[variable].tolist(),center=mean[variable].tolist(),
                scale=scale[variable].tolist(),weight=np.r_[intercept,weight[1:][variable]].tolist())


def fit_pooled_gate(x, ledger, available, train, labels, settings):
    width = x.shape[1]
    models = {}
    if settings["price"] is not None:
        arms = tuple(range(1,len(labels)))
        design = action_features(labels)
        shared = shared_models(x,ledger,available,train,arms,design,settings["penalty"])
        if shared is not None:
            base,helps,harms = shared
            for j,arm in enumerate(arms):
                seen = train[available[train,arm]]
                if not len(seen):
                    continue
                delta = ledger[seen,arm,1]-ledger[seen,0,1]
                models[labels[arm]] = dict(base=base,corrects=fix_action(helps,design[j],width),
                    regresses=fix_action(harms,design[j],width),cost=cost_coefficients(x[seen],delta))
    return dict(original=labels[0],width=width,settings=settings,actions=models)


def run(root, raw_readout=False):
    begin = perf_counter()
    if raw_readout:
        source = root/RAW
        physical = read(source/"manifest.json")
        acquisition = read(source/"ACQUISITION.json")
        assert (physical["status"],physical["states"],physical["readouts"],physical["errors"])==("complete",954,151,0)
        assert physical["registration"]==acquisition["registration"]
        proof,batches,keys,labels,panel,_ = load_raw_panel(root,acquisition)
        control = source/"AUDIT.json"
        reference = read(control)
        assert reference["acquisition"]==acquisition
        expected = reference["result"]
    else:
        _,proof,batches,keys,labels,panel,*_ = load_panel_with_long_resume(root)
        control = root/POOLED/"AUDIT.json"
        expected = read(control)["pooled"]
    design,raw,ledger,allowed,original,folds,seeds = panel
    names = (*labels,*INDEPENDENT)
    cohort = REG.with_name("cohort477.jsonl")
    early,categories = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    trace,final_settings = {},{}
    result = evaluate(design,early,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(late,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=names,continuation_labels=labels,
        replay_trace=trace,full_calibration=final_settings)
    assert json.loads(json.dumps(result)) == expected

    def weights(train, settings):
        return dict(continuation=fit_pooled_gate(early,ledger,allowed,train,labels,settings["continuation"]),
            restart=fit_gate(late,ledger,allowed,train,names,range(len(labels),len(names)),settings["restart"]),
            training_roster_sha256=sha256(json.dumps([keys[i] for i in train]).encode()).hexdigest())

    folder = root/(RAW_NAME if raw_readout else NAME)
    folder.mkdir(exist_ok=True)
    held = {fold:weights(np.flatnonzero(folds!=fold),settings) for fold,settings in result["folds"].items()}
    kept = json.loads(json.dumps(held))
    final = weights(np.arange(len(keys)),final_settings)
    subjects = {x["id"]:x for x in map(json.loads,cohort.read_text().splitlines())}
    index = {key:i for i,key in enumerate(keys)}
    path = root/FRONTIER
    sources = read(path/"AUDIT.json")["batches"]
    decisions,observed = [],set()
    for name,digest in sorted(sources.items()):
        evidence = path/"batches"/name
        assert portable_voc.hash_file(evidence)==digest
        block = read(evidence)
        for row in block["arms"]["512"]["rows"]:
            key = (row["id"],block["seed"])
            i = index[key]
            assert key not in observed
            observed.add(key)
            actionable = frozenset(arm for j,arm in enumerate(names) if allowed[i,j])
            capped = (row["answer"] or {}).get("finish_reason")=="length"
            features = {"answer":row["answer"]} if capped else row
            action = predict(kept[str(folds[i])],categories,subjects[key[0]],features,actionable)
            assert action==names[trace["combined"][i]], (key,action,names[trace["combined"][i]])
            pick = ledger[i,names.index(action)]
            decisions.append(dict(id=key[0],seed=key[1],fold=int(folds[i]),action=action,
                                  correct=int(pick[0]),generated=int(pick[1]),submitted=int(pick[2])))
    assert observed==set(keys) and len(observed)==954
    proof[str(control.relative_to(root))] = portable_voc.hash_file(control)
    ready = all(x["delta_pp"]>=.1 and x["generated_saving_pct"]>=50 for x in result["residual_correction"].values())
    algorithm = "cap512_pooled_raw_risk_v1" if raw_readout else "cap512_pooled_risk_v1"
    model = dict(schema=1,algorithm=algorithm,label="full development",
                 model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,development_sha256=portable_voc.hash_file(cohort),
                 categories=categories,folds={"0":final},held_assessment_ready=ready)
    outputs = {"FULL_DEV_WEIGHTS.json":json.dumps(model,indent=2)+"\n",
               "HELD_FOLD_WEIGHTS.json":json.dumps(dict(model,folds=held),indent=2)+"\n",
               "HELD_DEV_DECISIONS.jsonl":"".join(json.dumps(r)+"\n" for r in decisions)}
    for name,content in outputs.items():
        staged = folder/(name+".next")
        staged.write_text(content)
        staged.replace(folder/name)
    audit = dict(states=len(observed),batches=batches,sources=proof,
        products={name:portable_voc.hash_file(folder/name) for name in outputs},
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-begin,
        fully_fit_settings=final_settings,held_scoring=result["residual_correction"],held_assessment_ready=ready,
        scope="Single-policy export trained only on the 477 development questions. Formula validated "
        "by predicting all 954 pre-existing held-fold states after JSON round-trip. Full-fit weights "
        "themselves have no independent result. The independent cohort is unopened by this exporter.")
    receipt = folder/"AUDIT.next"
    receipt.write_text(json.dumps(audit,indent=2)+"\n")
    receipt.replace(folder/"AUDIT.json")
    print(json.dumps(dict(states=len(observed),settings=final_settings,ready=ready,seconds=audit["seconds"]),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--raw" in sys.argv[2:])
