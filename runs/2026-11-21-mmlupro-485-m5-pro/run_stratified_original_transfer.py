"""Time the frozen shared decision on all ARC development batches where purchases change."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_original_replacement import call_ledger
from collect_sciq_word_reviews import bind, register
from fit_range_actions import sources
from fit_range_original_pairs import ROOT, SEEDS, apply, make, terminal, train_bank
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from refit_stratified_original import forecast
from run_resume16_transfer import panels, run_batch
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,short_model=bind(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified"
    out=parent/"live";out.mkdir(exist_ok=True)
    fits=read(parent/"REFIT_FROZEN.json")["models"];model=fits["mean"]
    old,new=train_bank(root);rows=old+new;weights=[1]*len(rows)
    archive={r["id"]:r for r in sources(root)}
    for k,z in read(parent/"AUDIT.json")["by_id"].items():
        rows.append(make(k,archive[k]["question"],z["outcomes"]));weights.append(1/z["inclusion"])
    means=np.average([r["outcomes"] for r in rows],axis=0,weights=weights)
    refs={k:v for k,v in panels(root,word).items() if v[0].startswith("ARC-")}
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),frozen=hash_file(parent/"REFIT_FROZEN.json"),
        replay=hash_file(parent/"REFIT_TRANSFER.json"),inputs={k:v[-1] for k,v in refs.items()},forecast=means.tolist(),
        scope="Previously exposed 23 Challenge and 7 Easy. Source frozen, both fitted objectives had identical ARC actions. Time mean-gain policy against Original70 in counterbalanced complete batches. All decision, dispatch, calls and option emission inside candidate clock, model loading outside. Order within each candidate subbatch preserves original ordering. Forecast is design-weighted source per-arm per-seed mean. No independent test."))
    backend=None;receipts={};by_panel={};details={}
    for name,(panel,qs,cs,_,_) in sorted(refs.items()):
        j=SEEDS.index(int(Path(name).stem.split("-")[-1]));seed=SEEDS[j]
        assert all(r["id"] not in {v["id"] for v in rows} for r in qs)
        order=["original","candidate"] if (int(Path(name).stem.split("-")[-2])+j)%2==0 else ["candidate","original"]
        f=out/name
        if not f.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            ps=[(Problem(r["id"],r["question"],"-987654321",r["grader"]),seed) for r in qs]
            arms={}
            for a in order:
                tick=perf_counter()
                if a=="original":
                    data=baseline(backend,qmodel,v60,ps)
                else:
                    act=apply(forecast(model["model"],qs),model["selected"]["price"])
                    result={}
                    for arm in (0,1):
                        idx=np.flatnonzero(act==arm).tolist()
                        if not idx:continue
                        subset=[ps[i] for i in idx]
                        outs=baseline(backend,qmodel,v60,subset)["rows"] if arm else run_batch(backend,v60.short,subset,short_model)
                        for i,v in zip(idx,outs,strict=True):result[i]=dict(arm=arm,output=v)
                    data=dict(rows=[result[i] for i in range(len(ps))])
                data["wall"]=perf_counter()-tick;arms[a]=data
            atomic(f,dict(registration=seal,seed=seed,order=order,arms=arms))
        raw=read(f);assert raw["registration"]==seal and raw["order"]==order
        receipts[name]=hash_file(f);key=str(seed)
        data=by_panel.setdefault(panel,{}).setdefault(key,dict(wall=[0.,0.]))
        group=details.setdefault(panel,{}).setdefault(key,[])
        for i,a in enumerate(("original","candidate")):data["wall"][i]+=raw["arms"][a]["wall"]
        replay=read(parent/"REFIT_TRANSFER.json")["reports"][panel]["mean"]["purchases"]
        for v,old_control,b,c in zip(qs,cs,raw["arms"]["original"]["rows"],raw["arms"]["candidate"]["rows"],strict=True):
            k=v["id"];a=c["arm"];r=c["output"]
            assert a==int(k in replay)
            assert k==b["problem_id"]==old_control["problem_id"]
            call_ledger(b);control=terminal(v,b)
            assert control==terminal(v,old_control)
            if a:
                assert r["problem_id"]==k;call_ledger(r);cand=terminal(v,r)
            else:
                assert r["id"]==k
                g=len(r["initial"]["reasoning"])+int(r["forced"])+len(r["suffix"])+r["readout"]["generated"]+sum(t["generated"] for t in r["entry"])
                total=g+len(r["initial"]["prompt"])+r["resubmitted"]+r["readout"]["submitted"]+sum(t["submitted"] for t in r["entry"])
                assert (g,total)==(r["gen"],r["total"])
                cand=[int(grade_answer(r["text"],v["answer"],v["grader"]).correct),g,total]
            group.append(dict(id=k,arm=a,control=control,candidate=cand,forecast=means[j,a,1:].tolist()))
        print(name,flush=True)
    for panel,seeds in details.items():
        for seed,g in seeds.items():
            old=np.array([r["control"] for r in g]);new=np.array([r["candidate"] for r in g])
            expected=np.array([r["forecast"] for r in g])
            n=len(g);idx=np.random.default_rng(103313).integers(n,size=(20000,n))
            c=old[idx].sum(axis=1);a=new[idx].sum(axis=1)
            ci=np.column_stack([100*(a[:,0]-c[:,0])/n,100*(1-a[:,1:]/c[:,1:])])
            by_panel[panel][seed].update(n=n,original=old.sum(axis=0).tolist(),candidate=new.sum(axis=0).tolist(),
                paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist(),wape=(100*abs(expected-new[:,1:]).sum(axis=0)/new[:,1:].sum(axis=0)).tolist())
    atomic(out/"VERIFIED.json",dict(independent=False,registration=seal,by_panel=by_panel,receipts=receipts,rows=details))
    print(by_panel)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
