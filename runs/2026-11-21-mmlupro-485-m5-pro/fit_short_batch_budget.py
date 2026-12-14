"""Allocate predicted remaining computation across an arriving batch after its first drafts."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from fit_phase2_repair_policy import report
from fit_short_repair_value import data,fit,predict
from mmlupro_blind_option_vectors import atomic
from run_short_draft_repair import prepare
import portable_voc


@lru_cache(None)
def assignments(n):
    return np.array(list(product(range(3), repeat=n)),dtype=np.int8)


def stream(root):
    panels=data(root);source,_=prepare(root);groups={}
    for panel,batches in source.items():
        tag="ARC" if panel.startswith("ARC") else panel
        bank={(r["id"],r["seed"]):r for r in panels[tag]}
        groups.setdefault(tag,[])
        for file,b in batches.items():
            items=[bank[q["id"],c["seed"]] for q,_,c in b]
            assert 1<=len(items)<=8 and len({r["seed"] for r in items})==1
            groups[tag].append((panel+"/"+file,items))
    return groups


def predicted_batches(train,batches):
    heads=fit(train);values=np.stack([r["v"] for r in train]);delta=values[:,1:,1]-values[:,:1,1]
    clipped=np.array([[max(1,np.percentile(delta[:,a][delta[:,a]>0],q)) for a in (0,1)] for q in (5,95)])
    blocks=[]
    for name,rows in batches:
        model=predict(rows,heads);cost=np.clip(1024*model[:,:,1],*clipped)
        gain=np.column_stack((np.zeros(len(rows)),model[:,:,0]))
        gen=np.column_stack((np.zeros(len(rows)),cost))
        pool=assignments(len(rows))
        legal=np.array([r["allowed"] for r in rows]);pool=pool[~np.any((pool==1)&~legal[None,:],axis=1)]
        initial=np.array([r["v"][0,1] for r in rows]);idx=np.arange(len(rows))
        # The model predicts the unconditional restart cost because restarting repays
        # all Original70 work. No target control outcomes are used to set the budget.
        blocks.append((name,rows,pool,gain[idx,pool].sum(axis=1),
                       initial.sum()+gen[idx,pool].sum(axis=1),cost[:,1].sum(),initial,gen))
    return blocks


def allocate(blocks,budget):
    rows=[];actions=[];forecast=[];ledger={}
    for name,batch,assign,gain,spent,original_est,first,incremental in blocks:
        # When the paid first draws already exceed the forecast budget, zero
        # additional work is feasible and the spent tokens still appear in totals.
        cap=max(first.sum(),budget*original_est)
        valid=np.flatnonzero(spent<=cap+1.e-8)
        assert len(valid)>0
        k=valid[np.lexsort((spent[valid],-gain[valid]))[0]]
        pick=assign[k]
        rows.extend(batch);actions.extend(pick);forecast.extend(first+incremental[np.arange(len(batch)),pick])
        ledger[name]=dict(ids=[r["id"] for r in batch],seed=batch[0]["seed"],chosen=pick.tolist(),estimated_original=float(original_est),
                          target_budget=float(budget*original_est),forecast_spend=float(spent[k]),already_spent=int(first.sum()))
    return report(rows,actions,forecast,True),report(rows,actions,forecast,False),ledger


def run(root):
    groups=stream(root);results={}
    for held in ("old","fresh","ARC"):
        names=[k for k in groups if k!=held];trains=[[r for _,batch in groups[k] for r in batch] for k in names]
        estimates=[predicted_batches(trains[1-j],groups[k]) for j,k in enumerate(names)]
        trials=[]
        for budget in (.25,.35,.40,.45,.50):
            cv=[allocate(b,budget)[0] for b in estimates]
            stats=[s for c in cv for s in c.values()]
            rank=[-max(max(0.,2*s["gen"]/s["control_gen"]-1.) for s in stats),
                  min((s["correct"]-s["control_correct"])/s["n"] for s in stats),
                  sum(s["correct"] for s in stats),-sum(s["total"] for s in stats)]
            trials.append(dict(budget=budget,rank=rank))
        chosen=max(trials,key=lambda t:t["rank"])
        train=trains[0]+trains[1]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for _,batch in groups[held] for r in batch)
        tic=perf_counter();b=predicted_batches(train,groups[held]);p,s,l=allocate(b,chosen["budget"])
        results[held]=dict(selected=chosen,trials=trials,by_panel=p,by_seed=s,batches=l,offline_fit_and_route_seconds=perf_counter()-tic)
        print(held,chosen["budget"],[(k,v["correct"],v["gen"],v["control_gen"],v["repair"],v["restart"]) for k,v in p.items()])
    folder=root/"first-short-repair-development"
    atomic(folder/"BATCH_BUDGET_TRANSFER.json",dict(independent=False,groups=results,runner_sha=portable_voc.hash_file(Path(__file__)),
        source=portable_voc.hash_file(folder/"AUDIT.json"),
        scope="Before routing, all arrivals in an actual archived batch pay their hidden first draft. Choose one of accept, repair, full restart per row by exact enumeration of at most 3^8 assignments. Maximize predicted accuracy gain subject to a fraction of predicted Original70 generation. Clip each forecast action cost to training 5th/95th eligible percentiles. Two other cohorts calibrate budget and fit five question-bootstrap heads. Actual per-seed budgets, full inputs and cost forecast WAPE evaluated after selection. Decoding on changed subbatches and end-to-end latency are unmeasured."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
