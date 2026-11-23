"""Learn early termination relative to a strictly cross-fitted later policy."""

from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_cap_action_budget_floor import outcomes_384
from mmlupro_cap512_joint_routing import INDEPENDENT, decision_features
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_draft_action_audit import PRICES
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap-checkpoint-routing-development"


def features_384(root, keys):
    _,questions,_,batches = controls(root,"477")
    vectors = {}
    for _,ids,seed,short,_,_ in batches:
        for key,row in zip(ids,short["rows"],strict=True):
            assert (key,seed) not in vectors and (key,seed)==(row["id"],row["seed"])
            vectors[key,seed] = decision_features(questions[key],{"answer":row["answer"]},True)[0]
    assert vectors.keys()==set(keys)
    return np.asarray([vectors[key] for key in keys])


def analyze(earlier,short,eligible,early_moves,design,draft,late,ledger,allowed,original,folds,seeds,labels,reference):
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

    reference_report,full_actions = baseline(groups)
    assert json.loads(json.dumps(reference_report))==reference
    results = {}
    for limit_pct in (50,48,46):
        stops = np.zeros(len(folds),dtype=int)
        configurations = {}
        for fold in groups:
            train = tuple(key for key in groups if key!=fold)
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
            if feasible:
                _,penalty,price = max(feasible,key=lambda item:item[0])
            else:
                penalty,price = PENALTIES[0],None
            held = subset((fold,))
            stops[held] = choose(forecasts(train,(fold,),penalty),held,price)
            configurations[fold] = dict(penalty=penalty,price=price,feasible=bool(feasible))
        results[limit_pct] = dict(by_seed=summarize(all_rows,stops,full_actions),folds=configurations)
    return reference_report,results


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
    early,_ = add_categories(features_384(root,keys),keys,topics)
    draft,_ = add_categories(raw,keys,topics)
    late,_ = add_categories(design,keys,topics)
    prior = raw_path/"AUDIT.json"
    sources[str(prior.relative_to(root))] = portable_voc.hash_file(prior)
    reference,results = analyze(early,outcomes,enabled,early_moves,design,draft,late,ledger,allowed,
                                original,folds,seeds,labels,read(prior)["result"])
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    path = folder/("WITH_MEASURED_384.json" if include_readout else "AUDIT.json")
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(dict(states=len(keys),physical_batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-began,
        baseline=reference,results=results,early_actions=early_moves,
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
