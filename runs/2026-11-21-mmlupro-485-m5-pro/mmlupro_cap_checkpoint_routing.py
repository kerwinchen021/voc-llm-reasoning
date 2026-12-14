"""Learn early termination relative to a strictly cross-fitted later policy."""

from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from mathbench_route_development import fit_ridge
from mmlupro_cap_action_budget_floor import outcomes_384
from mmlupro_cap512_joint_routing import INDEPENDENT, decision_features
from mmlupro_cap512_pooled_freeze import RAW_NAME as FROZEN
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_draft_action_audit import PRICES
from mmlupro_cap_checkpoint_live import EXTEND, early_choice
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap-checkpoint-routing-development"


def checkpoint_inputs(root, keys):
    _,questions,_,batches = controls(root,"477")
    inputs = {}
    for _,ids,seed,short,_,_ in batches:
        for key,row in zip(ids,short["rows"],strict=True):
            assert (key,seed) not in inputs and (key,seed)==(row["id"],row["seed"])
            inputs[key,seed] = (questions[key],row["answer"])
    assert inputs.keys()==set(keys)
    return [inputs[key] for key in keys]


def ridge_weights(train, target, penalty):
    mean,scale = train.mean(axis=0),np.maximum(train.std(axis=0),1e-7)
    design = np.column_stack((np.ones(len(train)),(train-mean)/scale))
    regularization = np.eye(design.shape[1])*penalty
    regularization[0,0] = 0
    weights = solve(design.T @ design + regularization,design.T @ target,assume_a="pos")
    return dict(mean=mean.tolist(),scale=scale.tolist(),coefficients=weights.tolist())


def analyze(earlier,short,eligible,early_moves,design,draft,late,ledger,allowed,original,folds,seeds,labels,reference,
            export=None):
    groups = tuple(map(int,np.unique(folds)))
    seed_values = tuple(map(int,np.unique(seeds)))
    all_rows = np.arange(len(folds))

    @lru_cache(maxsize=None)
    def subset(group):
        return all_rows[np.isin(folds,group)]

    @lru_cache(maxsize=None)
    def baseline(group):
        rows = subset(group)
        records,legal = ledger[rows],allowed[rows]
        trace = {}
        result = evaluate(design[rows],draft[rows],records,legal,original[rows],folds[rows],seeds[rows],None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(records,labels),
            restart_panel=(late[rows],records,legal),restart_predictor=separate_risks(records[:,0,0],True),
            restart_penalties=PENALTIES,actions=(*labels,*INDEPENDENT),continuation_labels=labels,replay_trace=trace)
        chosen = trace["combined"]
        assert legal[np.arange(len(rows)),chosen].all()
        indices = np.zeros(len(folds),dtype=int)
        indices[rows] = chosen
        return result,indices

    @lru_cache(maxsize=None)
    def forecasts(train, held, penalty):
        _,reference_actions = baseline(train)
        train_rows = subset(train)
        evaluation_rows = subset(held)
        predictions = np.zeros((len(evaluation_rows),len(early_moves),2))
        for arm in range(len(early_moves)):
            rows = train_rows[eligible[train_rows,arm]]
            if len(rows):
                gains = short[rows,arm,:2]-ledger[rows,reference_actions[rows],:2]
                predictions[:,arm] = fit_ridge(earlier[rows],earlier[evaluation_rows],gains,penalty)
        return predictions

    def choose(predictions, rows, price):
        if price is None:
            return np.zeros(len(rows),dtype=int)
        utility = predictions[:,:,0]-price*predictions[:,:,1]
        utility = np.where(eligible[rows],utility,-np.inf)
        best = utility.argmax(axis=1)
        return np.where(utility[np.arange(len(rows)),best]>0,best+1,0)

    def summarize(rows, stop, longer):
        previous = ledger[rows,longer[rows]]
        selected = previous.copy()
        replaced = stop>0
        selected[replaced] = short[rows[replaced],stop[replaced]-1]
        results = {}
        for seed in seed_values:
            in_seed = seeds[rows]==seed
            actual,ref = selected[in_seed],previous[in_seed]
            hits,generated,submitted = actual.sum(axis=0)
            before,original_g,original_t = original[rows[in_seed]].sum(axis=0)
            change = actual[:,0]-ref[:,0]
            results[seed] = dict(n=int(in_seed.sum()),correct=int(hits),original_correct=int(before),
                delta_pp=float(100*(hits-before)/in_seed.sum()),
                generated=int(generated),submitted=int(submitted),
                generated_saving_pct=float(100*(1-generated/original_g)),
                total_saving_pct=float(100*(1-(generated+submitted)/original_t)),
                stop_at_384=int(replaced[in_seed].sum()),early_corrected=int((change>0).sum()),
                early_spoiled=int((change<0).sum()))
            if len(early_moves)>1:
                counts = np.bincount(stop[in_seed],minlength=len(early_moves)+1)
                results[seed]["checkpoint_actions"] = dict(
                    zip(("continue_to_512",*early_moves),counts.tolist(),strict=True))
        return results

    def calibration(train,limit_pct):
        rows = subset(train)
        _,inner_actions = baseline(train)
        limits = {seed:int(original[rows[seeds[rows]==seed],1].sum())*limit_pct//100
                  for seed in seed_values}
        feasible = []
        for penalty in PENALTIES:
            nested = {inner:forecasts(tuple(key for key in train if key!=inner),(inner,),penalty)
                      for inner in train}
            for price in PRICES:
                assigned = np.zeros(len(folds),dtype=int)
                for inner in train:
                    held = subset((inner,))
                    assigned[held] = choose(nested[inner],held,price)
                report = summarize(rows,assigned[rows],inner_actions)
                if all(v["generated"]<=limits[seed] for seed,v in report.items()):
                    key = tuple(min(v[field] for v in report.values()) for field in (
                        "delta_pp","total_saving_pct","generated_saving_pct"))
                    feasible.append((key,penalty,price))
        if not feasible:
            return dict(penalty=PENALTIES[0],price=None,feasible=False)
        _,penalty,price = max(feasible,key=lambda item:item[0])
        return dict(penalty=penalty,price=price,feasible=True)

    def freeze(train, settings):
        actions = {}
        if settings["price"] is not None:
            _,reference_actions = baseline(train)
            subset_train = subset(train)
            for arm,name in enumerate(early_moves):
                seen = subset_train[eligible[subset_train,arm]]
                if len(seen):
                    gains = short[seen,arm,:2]-ledger[seen,reference_actions[seen],:2]
                    actions[name] = ridge_weights(earlier[seen],gains,settings["penalty"])
        return dict(price=settings["price"],actions=actions)

    reference_report,full_actions = baseline(groups)
    assert json.loads(json.dumps(reference_report))==reference
    results = {}
    for limit_pct in (50,48,46):
        stops = np.zeros(len(folds),dtype=int)
        configurations = {}
        held_weights = {}
        for fold in groups:
            train = tuple(key for key in groups if key!=fold)
            settings = calibration(train,limit_pct)
            held = subset((fold,))
            stops[held] = choose(forecasts(train,(fold,),settings["penalty"]),held,settings["price"])
            configurations[fold] = settings
            if export is not None:
                held_weights[fold] = freeze(train,settings)
        results[limit_pct] = dict(by_seed=summarize(all_rows,stops,full_actions),folds=configurations)
        if export is not None:
            export[limit_pct] = dict(held=held_weights,decisions=stops)
    if export is not None:
        possible = [(limit,item["by_seed"]) for limit,item in results.items()
            if sum(row["stop_at_384"] for row in item["by_seed"].values())>0 and all(
                row["delta_pp"]>=.10 and row["generated_saving_pct"]>=50 for row in item["by_seed"].values())]
        if possible:
            order = ("delta_pp","generated_saving_pct","total_saving_pct")
            best,_ = max(possible,key=lambda entry:tuple(min(r[k] for r in entry[1].values()) for k in order))
            settings = calibration(groups,best)
            if settings["price"] is not None:
                export["candidate"] = dict(limit=best,settings=settings,gate=freeze(groups,settings))
    return reference_report,results


def export_checked(root, folder, variants, values, folds, eligible, categories, early_moves, results, sources):
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    for limit,item in variants.items():
        if limit=="candidate":
            continue
        gates = json.loads(json.dumps(item["held"]))
        for i,(subject,answer) in enumerate(values):
            if not eligible[i,0]:
                assert item["decisions"][i]==0
                continue
            gate = gates[str(folds[i])]
            action = EXTEND if gate["price"] is None else early_choice(gate,subject,answer,categories)
            assert action==(EXTEND,*early_moves)[item["decisions"][i]]
    proof = dict(verified_states_per_variant=len(values),variants=3,
        checkpoint_actions=early_moves,candidate_exported="candidate" in variants)
    if "candidate" in variants:
        chosen = variants["candidate"]
        limit = chosen["limit"]
        frozen = root/FROZEN
        files = [frozen/name for name in ("FULL_DEV_WEIGHTS.json","HELD_FOLD_WEIGHTS.json")]
        full,held = map(read,files)
        assert full["categories"]==held["categories"]==list(categories)
        assert full["model"]==held["model"]==portable_voc.MODEL_SHA
        assert full["q"]==held["q"]==portable_voc.Q_SHA
        full["folds"]["0"]["early"] = chosen["gate"]
        for fold,gate in variants[limit]["held"].items():
            held["folds"][str(fold)]["early"] = gate
        for data in (full,held):
            data.update(algorithm="checkpoint_384_512_paired_ridge",held_assessment_ready=True)
        candidate = folder/"candidate"
        candidate.mkdir(exist_ok=True)
        products = {}
        for path,data in zip(files,(full,held),strict=True):
            destination = candidate/path.name
            atomic(destination,data)
            products[destination.name] = portable_voc.hash_file(destination)
        atomic(candidate/"AUDIT.json",dict(states=len(values),held_assessment_ready=True,
            held_scoring=results[limit]["by_seed"],products=products,development_budget_pct=limit,
            source_artifacts={**sources,**{str(path.relative_to(root)):portable_voc.hash_file(path) for path in files}},
            exported_runtime_sha256=portable_voc.hash_file(Path(early_choice.__code__.co_filename))))
        proof["candidate_budget_pct"] = limit
        proof["weights"] = products
    return proof


def run(root, include_readout):
    began = perf_counter()
    raw_path = root/RAW
    sources,batches,keys,labels,values,_ = load_raw_panel(root,read(raw_path/"ACQUISITION.json"))
    design,raw,ledger,allowed,original,folds,seeds = values
    checkpoint_sources,early_moves,outcomes,enabled = outcomes_384(root,keys,ledger[:,0])
    if include_readout:
        assert len(early_moves)==3, "No completed 384-token readout receipts."
    else:
        early_moves,outcomes,enabled = early_moves[:1],outcomes[:,:1],enabled[:,:1]
    sources.update(checkpoint_sources)
    topics = REG.with_name("cohort477.jsonl")
    inputs = checkpoint_inputs(root,keys)
    early,categories = add_categories(np.asarray([decision_features(subject,{"answer":answer},True)[0]
                                                 for subject,answer in inputs]),keys,topics)
    draft,_ = add_categories(raw,keys,topics)
    late,_ = add_categories(design,keys,topics)
    prior = raw_path/"AUDIT.json"
    sources[str(prior.relative_to(root))] = portable_voc.hash_file(prior)
    exported = {} if include_readout else None
    reference,results = analyze(early,outcomes,enabled,early_moves,design,draft,late,ledger,allowed,
                                original,folds,seeds,labels,read(prior)["result"],exported)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    proof = None
    if include_readout:
        assert np.array_equal(enabled,np.broadcast_to(enabled[:,:1],enabled.shape))
        proof = export_checked(root,folder,exported,inputs,folds,enabled,categories,early_moves,results,sources)
    path = folder/("WITH_MEASURED_384.json" if include_readout else "AUDIT.json")
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(dict(states=len(keys),physical_batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-began,
        baseline=reference,results=results,early_actions=early_moves,weight_export=proof,
        scope="Previously exposed 477 questions. Stop candidates use features from the actual "
        "384-token draft. For a later-policy training target, the downstream 512 selector is "
        "retrained without the held row's question fold. During inner early-price calibration "
        "the entire inner-held fold is also excluded from downstream fitting for all early-fit labels. "
        "Held actions never use the later draft until the early gate chooses to continue. On continue, "
        "downstream costs are the original physical receipts. On stop, costs are the selected "
        "measured 384 action, including any paid readout and recovery. No independent data or new timing."),
        indent=2)+"\n")
    pending.replace(path)
    print(json.dumps({limit:item["by_seed"] for limit,item in results.items()},indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--with-readout" in sys.argv[2:])
