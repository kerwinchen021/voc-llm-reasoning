"""Fit paired continuation risks with per-batch limits chosen inside development folds."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_cap320_measured_routing import load
from mmlupro_cap512_pooled_risk import shared_models
from mmlupro_cap512_retry_risk import logistic_probability
from mmlupro_draft_action_audit import PRICES
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_action_headroom import data_477, data_485
import portable_voc


NAME = "mmlupro-cap320-paced-risk-development"
PENALTIES = {"ridge":(20.,80.,240.),"conditional":(10.,50.,150.)}
QUOTAS = (0,1,2,None)
PRICE_MULTIPLIERS = (1.,1.5,2.,3.)
PRESSURE_THRESHOLD = .5


def align_batches(root, study, provider, panel):
    _,keys,*_ = provider(root)
    batches = {}
    for name,ids,seed,*_ in controls(root,study)[3]:
        for qid in ids:
            assert (qid,seed) not in batches
            batches[qid,seed] = study+"/"+name
    assert set(batches)==set(keys)
    names = np.asarray([batches[key] for key in keys])
    assert len(names)==len(panel["seeds"])
    assert all(len(np.unique(panel["folds"][names==name]))==1 for name in set(names))
    return names


def paired_estimate(x,records,allowed,train,held,mode,penalty):
    arms = np.arange(1,records.shape[1])
    target = records[:,arms,:2]-records[:,0,None,:2]
    eligibility = allowed[np.ix_(train,arms)]
    assert np.all(eligibility==eligibility[:,[0]])
    fit = train[eligibility[:,0]]
    assert len(fit)>0
    linear = fit_ridge(x[fit],x[held],target[fit].reshape(len(fit),-1),80. if mode=="conditional" else penalty)
    estimates = linear.reshape(len(held),len(arms),2)
    if mode=="conditional":
        action = np.eye(len(arms))
        initial,helps,harms = shared_models(x,records,allowed,train,arms,action,penalty)
        base = logistic_probability(initial,x[held])[:,None]
        annotated = np.c_[np.repeat(x[held],len(arms),axis=0),np.tile(action,(len(held),1))]
        repair = logistic_probability(helps,annotated).reshape(len(held),len(arms))
        regress = logistic_probability(harms,annotated).reshape(len(held),len(arms))
        estimates[:,:,0] = (1-base)*repair-base*regress
    return np.concatenate((np.zeros((len(held),1,2)),estimates),axis=1)


def select(utility, allowed, groups, limit):
    """Restrict expensive plans to the largest gains over each row's shorter plan."""
    score = np.where(allowed,utility,-np.inf)
    shorter = score[:,:-1].argmax(axis=1)
    use = score[:,-1]>score[np.arange(len(score)),shorter]
    if limit is None:
        return np.where(use,score.shape[1]-1,shorter)
    chosen = shorter.copy()
    gain = score[:,-1]-score[np.arange(len(score)),shorter]
    for name in np.unique(groups[use]):
        candidates = np.flatnonzero(use&(groups==name))
        order = np.argsort(-gain[candidates],kind="stable")
        chosen[candidates[order[:limit]]] = score.shape[1]-1
    return chosen


def replay(names,panel,mode,pressure,pressure_price):
    records,allowed,original,seeds,folds,groups = (panel[k] for k in (
        "records","allowed","original","seeds","folds","groups"))
    x = panel["features"] if not pressure else np.c_[panel["features"],panel["pressure"]]
    ids = np.arange(len(folds))
    fold_values = tuple(map(int,np.unique(folds)))
    seed_values = tuple(map(int,np.unique(seeds)))
    extra = len(names)-1

    @lru_cache(maxsize=None)
    def estimate(train,held,penalty):
        return paired_estimate(x,records,allowed,ids[np.isin(folds,train)],ids[folds==held],mode,penalty)

    def pick(rows,estimates,price,quota,multiplier):
        if price is None:
            return np.zeros(len(rows),dtype=int)
        price_by_row = price*np.where(panel["pressure"][rows]>PRESSURE_THRESHOLD,multiplier,1.)
        utility = estimates[:,:,0]-price_by_row[:,None]*estimates[:,:,1]
        return select(utility,allowed[rows],groups[rows],quota)

    def stats(rows,chosen):
        outcomes = records[rows,chosen]
        result = {}
        for seed in seed_values:
            mask = seeds[rows]==seed
            correct,gen,sub = map(int,outcomes[mask].sum(axis=0))
            start,original_gen,original_total = map(int,original[rows[mask]].sum(axis=0))
            n = int(mask.sum())
            result[seed] = dict(n=n,correct=correct,original_correct=start,
                accuracy_delta_pp=100*(correct-start)/n,generated=gen,submitted=sub,
                generated_saving_pct=100*(1-gen/original_gen),
                total_saving_pct=100*(1-(gen+sub)/original_total),
                accuracy_pass=(correct-start)*1000>=n,budget_pass=2*gen<=original_gen,
                actions=dict(zip(names,np.bincount(chosen[mask],minlength=len(names)).tolist(),strict=True)))
        return result

    policies = {}
    for quotas in ((None,),QUOTAS):
        decisions,settings = np.zeros(len(ids),dtype=int),{}
        for test in fold_values:
            train = tuple(f for f in fold_values if f!=test)
            learning,held = ids[folds!=test],ids[folds==test]
            lowest = None
            for penalty in PENALTIES[mode]:
                inner = np.zeros((len(learning),len(names),2))
                for f in train:
                    inner[folds[learning]==f] = estimate(tuple(g for g in train if f!=g),f,penalty)
                for price in PRICES:
                    multipliers = PRICE_MULTIPLIERS if pressure_price and price else (1.,)
                    for quota in quotas:
                        for multiplier in multipliers:
                            summary = stats(learning,pick(learning,inner,price,quota,multiplier))
                            if not all(row["budget_pass"] for row in summary.values()):
                                continue
                            key = (min(r["accuracy_delta_pp"] for r in summary.values()),
                                   min(r["total_saving_pct"] for r in summary.values()),
                                   min(r["generated_saving_pct"] for r in summary.values()))
                            if lowest is None or key>lowest[0]:
                                lowest = key,penalty,price,quota,multiplier
            if lowest is None:
                settings[test] = dict(fallback=names[0])
                continue
            _,penalty,price,quota,multiplier = lowest
            decisions[held] = pick(held,estimate(train,test,penalty),price,quota,multiplier)
            settings[test] = dict(penalty=penalty,price=price,batch_long_limit=quota)
            if pressure_price:
                settings[test]["dense_price_multiplier"] = multiplier
            if quota is not None:
                for group in np.unique(groups[held]):
                    assert int(np.sum((decisions[held]==extra)&(groups[held]==group)))<=quota
        assert allowed[ids,decisions].all()
        tag = "unlimited" if quotas==(None,) else "inner_selected_quota"
        policies[tag] = dict(by_seed=stats(ids,decisions),folds=settings)
    return policies


def run(root, only_477, pressure_price):
    sources,names,panels = load(root,("477",) if only_477 else ("477","485"))
    for study,panel in panels.items():
        panel["groups"] = align_batches(root,study,data_477 if study=="477" else data_485,panel)
    cohort = {k:np.concatenate([p[k] for p in panels.values()]) for k in panels["477"]}
    results = {mode:{tag:replay(names,cohort,mode,pressure,pressure_price) for tag,pressure in (
        ("draft_only",False),("draft_and_batch_fraction",True))} for mode in PENALTIES}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    tag = "477_ONLY" if only_477 else "AUDIT"
    filename = folder/(tag+("_PRESSURE_PRICE.json" if pressure_price else ".json"))
    staged = filename.with_suffix(".next")
    staged.write_text(json.dumps(dict(sources=sources, states={k:len(p["seeds"]) for k,p in panels.items()},
        runner=portable_voc.hash_file(Path(__file__)), risk=portable_voc.hash_file(Path(shared_models.__code__.co_filename)),
        results=results, dense_price_threshold=PRESSURE_THRESHOLD if pressure_price else None,
        scope="Development replay. A question and its batch remain in one fold. "
        "Scores use the raw 320 checkpoint, with optional fraction of drafts reaching it. No readout "
        "has been paid yet. Only one extra long plan is available per row. Its ranking is relative to "
        "the strongest shorter plan predicted at that checkpoint. Prices, quotas and shrinkage are "
        "selected inside the training data. No new inference or full adaptive timing."),indent=2)+"\n")
    staged.replace(filename)
    for mode,versions in results.items():
        for tag,cases in versions.items():
            for case,report in cases.items():
                print(mode,tag,case,{s:(v["correct"],round(v["generated_saving_pct"],2),
                    round(v["total_saving_pct"],2),v["actions"][names[-1]]) for s,v in report["by_seed"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--only-477",action="store_true")
    parser.add_argument("--pressure-price",action="store_true")
    args = parser.parse_args()
    run(args.root,args.only_477,args.pressure_price)
