"""Train nested two-checkpoint policies with a common short continuation menu."""

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_draft_action_audit import PRICES
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_training_data import load
import portable_voc


NAME = "mmlupro-mixed-short-route-development"
PRICE_LATE = (None,.00025,.0005,.001,.002)
PENALTY = 80.
EARLY = ACTIONS.index("readout_384")
RAW = ACTIONS.index("raw_readout_0")


def fit_route(panels, max_additional):
    early,late,ledger,allowed,original,folds,seeds = (np.concatenate(
        [getattr(panel,field) for panel in panels.values()]) for field in (
        "early","late","ledger","eligible","original","folds","seeds"))
    ids = np.arange(len(folds))
    groups = tuple(map(int,np.unique(folds)))
    seed_values = tuple(map(int,np.unique(seeds)))
    continuation = tuple(i for i,name in enumerate(ACTIONS)
        if name.endswith("_112") and max_additional>=112 or name.endswith("_224") and max_additional>=224)
    default = np.where(allowed[:,RAW],RAW,0)
    early_default = np.where(allowed[:,EARLY],EARLY,default)

    @lru_cache(maxsize=None)
    def subset(use):
        return ids[np.isin(folds,use)]

    @lru_cache(maxsize=None)
    def late_scores(train, held):
        training,rows = subset(train),subset(held)
        estimates = np.zeros((len(rows),1+len(continuation),2))
        for j,arm in enumerate(continuation,1):
            seen = training[allowed[training,arm]]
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
        seen = training[allowed[training,EARLY]]
        targets = cross_fitted_late(train,late_price)
        delta = ledger[seen,EARLY,:2]-ledger[seen,targets[seen],:2]
        return fit_ridge(early[seen],early[subset(held)],delta,PENALTY)

    def choose_early(predictions,rows,late_actions,price):
        if price is None:
            return late_actions
        stop = allowed[rows,EARLY] & (predictions[:,0]-price*predictions[:,1]>0)
        return np.where(stop,EARLY,late_actions)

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
                counts=dict(zip(ACTIONS,np.bincount(chosen[mask],minlength=len(ACTIONS)).tolist(),strict=True)),
                passes=1000*(hits-old)>=n and 2*generated<=ref_g)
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
                actions = default.copy()
                for inner in train:
                    held = subset((inner,))
                    actions[held] = choose_early(nested[inner],held,held_late[held],early_price)
                summary = stats(training,actions[training])
                if all(v["generated_saving_pct"]>=50 for v in summary.values()):
                    key = tuple(min(v[field] for v in summary.values()) for field in
                                ("delta_pp","total_saving_pct","generated_saving_pct"))
                    available.append((key,late_price,early_price))
        if not available:
            configs[fold] = dict(fallback="always_readout_384")
            continue
        _,late_price,early_price = max(available,key=lambda item:item[0])
        held = subset((fold,))
        choices[held] = choose_early(early_scores(train,(fold,),late_price),held,
                                     late_choices(train,(fold,),late_price),early_price)
        configs[fold] = dict(late_price=late_price,early_price=early_price)
    assert allowed[ids,choices].all()
    return dict(by_seed=stats(ids,choices),folds=configs,fixed_readout_384=stats(ids,early_default))


def run(root):
    categories,panels = load(root)
    results = {limit:fit_route(panels,limit) for limit in (112,224)}
    out = root/NAME
    out.mkdir(exist_ok=True)
    staged = out/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=sum(len(panel.keys) for panel in panels.values()),
        sources=next(iter(panels.values())).sources,runner_sha256=portable_voc.hash_file(Path(__file__)),
        categories=categories,results=results,scope="Nested grouped development replay on the exposed 477 "
        "and 485 panels. Fit only from the raw evidence available at each decision. Price settings use "
        "inner held decisions across all four seeds, and the later action used to construct each early "
        "training label is also cross-fitted. No independent data, blind recourse or new timing."),
        indent=2)+"\n")
    staged.replace(out/"AUDIT.json")
    print(json.dumps({limit:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                            for seed,row in v["by_seed"].items()} for limit,v in results.items()},indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
