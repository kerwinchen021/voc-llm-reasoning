"""Train nested two-checkpoint policies with a common short continuation menu."""

from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_blind_restart import CAPS
from mmlupro_cap384_blind_recourse import BLIND, NAME as RECOURSE, account
from mmlupro_draft_action_audit import PRICES
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_training_data import load
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


NAME = "mmlupro-mixed-short-route-development"
PRICE_LATE = (None,.00025,.0005,.001,.002)
PENALTY = 80.
EARLY = ACTIONS.index("readout_384")
RAW = ACTIONS.index("raw_readout_0")


def extend_with_blind(root, panels):
    folder = root/RECOURSE
    proof = read(folder/"AUDIT.json")
    state = read(folder/"manifest.json")
    assert (state["status"],state["attempts"],state["states"],state["errors"])==("complete",273,954,0)
    assert proof["registration"]==state["registration"] and len(proof["batches"])==120
    roster = REG.with_name("cohort477.jsonl")
    subjects = {r["id"]:Problem(r["id"],r["question"],r["answer"],r["grader"])
                for r in map(json.loads,roster.read_text().splitlines())}

    def score(problem,text):
        return bool(grade_answer(text,problem.answer,problem.grader).correct)

    expanded = {}
    for cohort,panel in panels.items():
        extra = np.repeat(panel.ledger[:,EARLY,None],len(BLIND),axis=1)
        eligible = np.zeros(extra.shape[:2],dtype=bool)
        if cohort=="477":
            index = {key:i for i,key in enumerate(panel.keys)}
            visited = set()
            for name,digest in proof["batches"].items():
                batch = checked_batch(folder/"batches"/name,digest)
                for qid,receipt in zip(batch["ids"],batch["rows"],strict=True):
                    key = (qid,batch["seed"])
                    assert key not in visited
                    visited.add(key)
                    i = index[key]
                    assert (receipt is not None)==bool(panel.eligible[i,EARLY])
                    if receipt is not None:
                        extra[i] = [cost for cap in CAPS for cost in account(
                            panel.ledger[i,EARLY],receipt,cap,subjects[qid],score)]
                        eligible[i] = True
            assert visited==set(panel.keys) and eligible[:,0].sum()==273
        sources = {**panel.sources,str((folder/"AUDIT.json").relative_to(root)):portable_voc.hash_file(folder/"AUDIT.json")}
        expanded[cohort] = replace(panel,ledger=np.column_stack((panel.ledger,extra)),
                                   eligible=np.column_stack((panel.eligible,eligible)),sources=sources)
    return expanded,(*ACTIONS,*BLIND)


def cap_extensions(actions, preference, rows, batch_codes, capped, dense, quota):
    """Retain the strongest predicted continuation advantages within each dense batch."""
    active = capped[rows] & dense[rows] & (actions<EARLY)
    for code in np.unique(batch_codes[rows[active]]):
        contend = np.flatnonzero(active & (batch_codes[rows]==code))
        if len(contend)>quota:
            order = np.argsort(preference[contend],kind="stable")
            actions[contend[order[quota:]]] = EARLY
    return actions


def fit_route(panels, max_additional, names=ACTIONS, replay_choices=None, quotas=(None,),
              long_batch_ceiling=None, extra_early=(), late_predictor=None, early_predictor=None,
              early_allocator=None):
    early,late,ledger,allowed,original,folds,seeds = (np.concatenate(
        [getattr(panel,field) for panel in panels.values()]) for field in (
        "early","late","ledger","eligible","original","folds","seeds"))
    ids = np.arange(len(folds))
    groups = tuple(map(int,np.unique(folds)))
    seed_values = tuple(map(int,np.unique(seeds)))
    long_actions = tuple(i for i,name in enumerate(ACTIONS) if name.startswith("long_"))
    continuation = tuple(i for i,name in enumerate(ACTIONS)
        if name.endswith("_112") and max_additional>=112 or name.endswith("_224") and max_additional>=224 or
        i in long_actions and max_additional>=512)
    early_options = np.array([EARLY,*[i for i,name in enumerate(names)
        if name in extra_early or name in BLIND and int(name.rsplit("_",1)[-1])<=max_additional]])
    default = np.where(allowed[:,RAW],RAW,0)
    early_default = np.where(allowed[:,EARLY],EARLY,default)
    use_quota = len(quotas)>1
    batch_codes = dense = None
    if use_quota or long_batch_ceiling is not None or early_allocator is not None:
        _,batch_codes = np.unique(np.concatenate([panel.batches for panel in panels.values()]),return_inverse=True)
        counts = np.bincount(batch_codes)
        at_cap = np.bincount(batch_codes,weights=allowed[:,EARLY])
        pressure = (at_cap/counts)[batch_codes]
        dense = pressure>.25
        if long_batch_ceiling is not None:
            allowed[np.ix_(pressure>long_batch_ceiling,long_actions)] = False
    if late_predictor is not None:
        candidate_ledger = np.column_stack((ledger[ids,default][:,None],ledger[:,continuation]))
        candidate_labels = ("stop_512",*(names[i] for i in continuation))
        candidate_indices = tuple(range(1,len(candidate_labels)))
        candidate_legal = np.column_stack((np.ones(len(ids),dtype=bool),allowed[:,continuation]))
        late_prediction = late_predictor(candidate_ledger,candidate_labels)

    @lru_cache(maxsize=None)
    def subset(use):
        return ids[np.isin(folds,use)]

    @lru_cache(maxsize=None)
    def late_scores(train, held):
        training,rows = subset(train),subset(held)
        if late_predictor is not None:
            return late_prediction(late,training,rows,candidate_legal,candidate_indices,PENALTY)
        estimates = np.zeros((len(rows),1+len(continuation),2))
        for j,arm in enumerate(continuation,1):
            seen = training[allowed[training,arm]]
            if len(seen):
                delta = ledger[seen,arm,:2]-ledger[seen,default[seen],:2]
                estimates[:,j] = fit_ridge(late[seen],late[rows],delta,PENALTY)
        return estimates

    @lru_cache(maxsize=None)
    def late_choices(train, held,price):
        rows = subset(held)
        actions = default[rows]
        if price is None:
            return actions
        estimates = late_scores(train,held)
        utility = estimates[:,:,0]-price*estimates[:,:,1]
        legal = np.column_stack((np.ones(len(rows),dtype=bool),allowed[np.ix_(rows,continuation)]))
        best = np.argmax(np.where(legal,utility,-np.inf),axis=1)
        changed = best>0
        actions[changed] = np.asarray(continuation)[best[changed]-1]
        return actions

    @lru_cache(maxsize=None)
    def cross_fitted_late(groups,price):
        actions = default.copy()
        for fold in groups:
            train = tuple(f for f in groups if f!=fold)
            actions[subset((fold,))] = late_choices(train,(fold,),price)
        return actions

    @lru_cache(maxsize=None)
    def early_scores(train,held,late_price):
        training = subset(train)
        targets = cross_fitted_late(train,late_price)
        rows = subset(held)
        estimates = np.zeros((len(rows),len(early_options),2))
        predictor = early_predictor(ledger[ids,targets,0]) if early_predictor is not None else None
        for j,arm in enumerate(early_options):
            seen = training[allowed[training,arm]]
            if len(seen):
                delta = ledger[seen,arm,:2]-ledger[seen,targets[seen],:2]
                estimates[:,j] = (predictor(early,seen,rows,delta,PENALTY)
                                  if predictor is not None else fit_ridge(early[seen],early[rows],delta,PENALTY))
        return estimates

    def choose_early(predictions,rows,late_actions,price,quota):
        if price is None and quota is None:
            return late_actions
        if early_allocator is not None and quota is not None:
            assert early_options.tolist()==[EARLY]
            return early_allocator(predictions[:,0],late_actions,batch_codes[rows],
                                   allowed[rows,EARLY],quota,price)
        utility = np.where(allowed[np.ix_(rows,early_options)],predictions[:,:,0]-(price or 0)*predictions[:,:,1],-np.inf)
        best = utility.argmax(axis=1)
        stop = utility[np.arange(len(rows)),best]>0 if price is not None else np.zeros(len(rows),dtype=bool)
        actions = np.where(stop,early_options[best],late_actions)
        if quota is not None:
            return cap_extensions(actions,utility[:,0],rows,batch_codes,allowed[:,EARLY],dense,quota)
        return actions

    def stats(rows,chosen):
        answer = ledger[rows,chosen]
        out = {}
        for seed in seed_values:
            mask = seeds[rows]==seed
            if not mask.any():
                continue
            hits,generated,submitted = map(int,answer[mask].sum(axis=0))
            old,ref_g,ref_t = map(int,original[rows[mask]].sum(axis=0))
            n = int(mask.sum())
            out[seed] = dict(n=n,correct=hits,original_correct=old,delta_pp=100*(hits-old)/n,
                generated=generated,submitted=submitted,generated_saving_pct=100*(1-generated/ref_g),
                total_saving_pct=100*(1-(generated+submitted)/ref_t),
                counts=dict(zip(names,np.bincount(chosen[mask],minlength=len(names)).tolist(),strict=True)),
                passes=1000*(hits-old)>=n and 2*generated<=ref_g)
            if use_quota and early_allocator is None:
                out[seed]["continued_dense_checkpoints"] = int(np.sum(allowed[rows[mask],EARLY] &
                    dense[rows[mask]] & (chosen[mask]<EARLY)))
        return out

    configs = {}
    choices = early_default.copy()
    for fold in groups:
        train = tuple(f for f in groups if f!=fold)
        training = subset(train)
        available = []
        for late_price in PRICE_LATE:
            nested = {inner:early_scores(tuple(f for f in train if f!=inner),(inner,),late_price) for inner in train}
            held_late = cross_fitted_late(train,late_price)
            for early_price in PRICES:
                for quota in quotas:
                    actions = default.copy()
                    for inner in train:
                        held = subset((inner,))
                        actions[held] = choose_early(nested[inner],held,held_late[held],early_price,quota)
                    summary = stats(training,actions[training])
                    if all(v["generated_saving_pct"]>=50 for v in summary.values()):
                        key = tuple(min(v[field] for v in summary.values()) for field in
                                    ("delta_pp","total_saving_pct","generated_saving_pct"))
                        available.append((key,late_price,early_price,quota))
        if not available:
            configs[fold] = dict(fallback="always_readout_384")
            continue
        _,late_price,early_price,quota = max(available,key=lambda item:item[0])
        held = subset((fold,))
        choices[held] = choose_early(early_scores(train,(fold,),late_price),held,
                                     late_choices(train,(fold,),late_price),early_price,quota)
        configs[fold] = dict(late_price=late_price,early_price=early_price)
        if use_quota:
            key = "dense_batch_max_extensions" if early_allocator is None else "predicted_extra_tokens_per_item"
            configs[fold][key] = quota
    assert allowed[ids,choices].all()
    if replay_choices is not None:
        replay_choices.extend(choices.tolist())
    return dict(by_seed=stats(ids,choices),folds=configs,fixed_readout_384=stats(ids,early_default))


def run(root, include_blind=False):
    categories,panels = load(root)
    if include_blind:
        panels,names = extend_with_blind(root,panels)
    else:
        names = ACTIONS
    results = {limit:fit_route(panels,limit,names) for limit in (112,224)}
    out = root/NAME
    out.mkdir(exist_ok=True)
    result = out/("WITH_BLIND.json" if include_blind else "AUDIT.json")
    staged = result.with_suffix(".next")
    staged.write_text(json.dumps(dict(states=sum(len(panel.keys) for panel in panels.values()),
        sources=next(iter(panels.values())).sources,runner_sha256=portable_voc.hash_file(Path(__file__)),
        categories=categories,results=results,with_blind=include_blind,scope="Nested grouped development replay on the exposed 477 "
        "and 485 panels. Fit only from the raw evidence available at each decision. Price settings use "
        "inner held decisions across all four seeds, and the later action used to construct each early "
        "training label is also cross-fitted. The optional blind recourse is enabled only on measured "
        "477 states. No independent data or new timing."),
        indent=2)+"\n")
    staged.replace(result)
    print(json.dumps({limit:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                            for seed,row in v["by_seed"].items()} for limit,v in results.items()},indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--with-blind" in sys.argv[2:])
