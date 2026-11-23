"""Acquire missing Original70 labels under a fixed stratified design and score the prior frozen Q."""
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_original_replacement import call_ledger
from collect_sciq_word_reviews import bind, register, roster
from fit_range_actions import sources
from fit_range_original_pairs import ROOT, SEEDS, apply, make, predict, report, terminal
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import lines
from voc_baseline.data import Problem


def design(root,model):
    folder=root/ROOT;src=folder/"sciq";word=src/"word-numbers"
    db={r["id"]:r for r in lines(src/"train.jsonl")+roster(word,"training")+lines(folder/"range-training-mixed/training.jsonl")}
    bank={r["id"]:r for r in sources(root)}
    cells=defaultdict(list)
    for k,r in bank.items():
        if k in model["folds"]:continue
        hits=sum(r["outcomes"][j][1][0] for j in range(2))
        group="length" if r["form"] in ("metric","customary") else r["form"]
        cells[f"{group}/{hits}"].append(k)
    plan={};idx=[]
    for name,keys in sorted(cells.items()):
        order=sorted(keys,key=lambda k:sha256(("matched-original-stratum-v1/"+k).encode()).digest())
        chosen=order[:2];plan[name]=dict(eligible=len(keys),chosen=chosen,inclusion=len(chosen)/len(keys))
        idx.extend(chosen)
    idx.sort(key=lambda k:sha256(("matched-original-batch-v1/"+k).encode()).digest())
    assert len(set(idx))==len(idx) and sum(len(x) for x in cells.values())==146
    return db,bank,plan,idx


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,qmodel,plan,_=bind(root)
    folder=root/ROOT/"range-training-mixed/original-pairs";out=folder/"stratified";out.mkdir(exist_ok=True)
    prior=read(folder/"FROZEN.json")["fits"]["twenty_four"];db,bank,strata,ids=design(root,prior)
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),prior=hash_file(folder/"FROZEN.json"),
        backend=hash_file(Path(baseline.__code__.co_filename)),q=qmodel.sha256,strata=strata,roster=ids,seeds=list(SEEDS),
        rule="Remaining 146 author training questions. Up to two IDs per source form and number of correct archived fixed16 seeds (0,1,2). Hash-only within cells. Run Original70 blind. Score prior frozen entry Q before any update; report sample and design-weighted counts. Fixed16 historical component, real Original70 timing only."))
    strata_by_id={k:(name,cell["inclusion"]) for name,cell in strata.items() for k in cell["chosen"]}
    backend=None;receipts={};measured=defaultdict(dict);wall=Counter()
    for start in range(0,len(ids),8):
        group=ids[start:start+8]
        for j,seed in enumerate(SEEDS):
            name=f"{start//8:03d}-{seed}.json";f=out/name
            if not f.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                ps=[(Problem(k,db[k]["question"],"-987654321",db[k]["grader"]),seed) for k in group]
                tick=perf_counter();arm=baseline(backend,qmodel,v60,ps);seconds=perf_counter()-tick
                atomic(f,dict(registration=seal,seed=seed,arm=arm,seconds=seconds))
            raw=read(f);assert raw["registration"]==seal and raw["seed"]==seed
            receipts[name]=hash_file(f);wall[str(seed)]+=raw["seconds"]
            for k,r in zip(group,raw["arm"]["rows"],strict=True):
                assert r["problem_id"]==k and r["seed"]==seed
                g=terminal(db[k],r);ledger=call_ledger(r)
                assert (sum(y for _,y in ledger),sum(x+y for x,y in ledger))==tuple(g[1:])
                measured[k][str(seed)]=dict(original=g,fixed16=bank[k]["outcomes"][j][1])
            print(name,flush=True)
    dataset=[make(k,db[k]["question"],measured[k]) for k in ids]
    action=apply(predict(prior["model"],dataset),prior["selected"]["price"])
    summary=report(dataset,action)
    design_weight=np.array([1/strata_by_id[r["id"]][1] for r in dataset])
    assert abs(design_weight.sum()-146)<1e-7
    outcomes=np.array([r["outcomes"] for r in dataset])
    selected=outcomes[np.arange(len(dataset)),:,action,:]
    weighted={tag:np.einsum("i,ijk->jk",design_weight,data).tolist() for tag,data in
              [("candidate",selected),("fixed16",outcomes[:,:,0]),("original",outcomes[:,:,1])]}
    joint=Counter();detail={}
    for i,k in enumerate(ids):
        delta=outcomes[i,:,1,0]-outcomes[i,:,0,0];joint[str(tuple(map(int,delta)))]+=1
        detail[k]=dict(stratum=strata_by_id[k][0],inclusion=strata_by_id[k][1],outcomes=measured[k],selected=int(action[i]))
    atomic(out/"AUDIT.json",dict(training_only=True,independent=False,registration=seal,receipts=receipts,by_id=detail,
          frozen_prediction=summary,weighted_population_estimates=weighted,paired_gain_counts=joint,original_seconds=wall))
    print(summary,weighted,joint)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
