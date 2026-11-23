"""Measure the complete frozen terminal-answer purchase and Original70 on unchanged question batches."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_original_replacement import call_ledger
from buy_native_answer import ROOT, SEEDS, action, apply, bank, observation, score
from collect_sciq_word_reviews import bind, register
from fit_range_original_pairs import terminal
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import lines
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer, extract_answer
from voc_baseline.inference import derived_seed

CUE="\n\nFinal answer: "+r"\boxed{"


def strategy(b,qs,seed,policy):
    prompts=[b.prepare(q["question"]) for q in qs]
    initial=b.generate_many([(p,128,derived_seed(seed,q["id"],"checkpoint"),True) for q,p in zip(qs,prompts,strict=True)])
    contexts=[];rows=[];requests=[];ix=[]
    for i,(q,p,d) in enumerate(zip(qs,prompts,initial,strict=True)):
        ctx=p+d.token_ids+b.finalization_suffix(d);contexts.append(ctx)
        vals=options(q["question"]);suffix=[b.encode(v+"}") for v in vals]
        ro=None;use=2
        if policy["name"]!="always_native":
            ro=readout(b,scorer_for(b),ctx+b.encode(CUE),suffix,vals)
            x=observation(q["question"],d.token_ids,ro,lambda z:b.tokenizer.decode(z,skip_special_tokens=True))
            use=action(policy["name"],ro["margin"],score(policy["model"],x))
        if use:
            requests.append((ctx,160,derived_seed(seed,q["id"],"capped-native-answer"),False));ix.append(i)
        rows.append(dict(id=q["id"],seed=seed,initial=d.token_ids,initial_finish=d.finish_reason,prompt=len(p),ctx=len(ctx),first=ro,
                         use=use,native=[],finish=None,second=None))
    for i,d in zip(ix,b.generate_many(requests) if requests else [],strict=True):
        q=qs[i];r=rows[i];r.update(native=d.token_ids,finish=d.finish_reason)
        text=b.tokenizer.decode(d.token_ids,skip_special_tokens=True)
        if d.finish_reason=="eos" or (extract_answer(text) is not None and r"\boxed{" in text):
            r["text"]=text
        else:
            vals=options(q["question"]);r["second"]=readout(b,scorer_for(b),contexts[i]+d.token_ids+b.encode(CUE),
                                                            [b.encode(v+"}") for v in vals],vals)
            r["text"]=r"\boxed{"+vals[r["second"]["choice"]]+"}"
    for r,q in zip(rows,qs,strict=True):
        if not r["use"]:r["text"]=r"\boxed{"+options(q["question"])[r["first"]["choice"]]+"}"
        rs=[v for v in (r["first"],r["second"]) if v]
        r["gen"]=len(r["initial"])+len(r["native"])+sum(v["generated"] for v in rs)
        r["sub"]=r["prompt"]+int(bool(r["use"]))*r["ctx"]+sum(v["submitted"] for v in rs)
    return dict(rows=rows)


def run(root,role):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,_=bind(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail";frozen=read(parent/"PURCHASE_FROZEN.json")
    policy=frozen["policy"];ref={};protected=set(frozen["ids"])
    if role=="math":
        folder=parent/"prospective-math";m=read(folder/"REGISTRATION.json")
        assert m["cohort"]==hash_file(folder/"cohort.jsonl") and m["policy"]==hash_file(parent/"PURCHASE_FROZEN.json")
        qs=lines(folder/"cohort.jsonl");out=folder/"live"
        for i in range(0,len(qs),8):
            for s in SEEDS:ref[f"MathQA-{i//8:03d}-{s}.json"]=("MathQA",qs[i:i+8],None,None,m["cohort"])
    elif role=="science":
        ref=panels(root,word);out=parent/"science-live"
    else:raise ValueError(role)
    out.mkdir(exist_ok=True)
    # Conditional source mean, including the whole sunk probe if the native answer was purchased.
    train=bank(root);picked=apply(policy,train);pred={}
    for s in SEEDS:
        for a in (0,1,2):
            ii=[i for i,r in enumerate(train) if r["seed"]==s and picked[i]==a]
            if not ii:ii=[i for i,r in enumerate(train) if r["seed"]==s]
            pred[f"{s}/{a}"]=np.average([train[i]["outcomes"][a][1:] for i in ii],axis=0,weights=[train[i]["weight"] for i in ii]).tolist()
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),q=qmodel.sha256,frozen=hash_file(parent/"PURCHASE_FROZEN.json"),
        inputs={k:v[-1] for k,v in ref.items()},forecasts=pred,role=role,scope="Complete end-to-end policy and Original70 on the same blind input batches. Alternate arm order by batch and seed. Timing starts before strategy decisions and excludes initial model loading and post-hoc grading. All generated tokens and every submitted prompt charged, including discarded numeric reads."))
    backend=None;receipts={};details={};report={}
    for name,(panel,qs,previous,_,_) in sorted(ref.items()):
        s=int(Path(name).stem.split("-")[-1]);j=SEEDS.index(s);i=int(Path(name).stem.split("-")[-2])
        assert not protected.intersection(q["id"] for q in qs)
        f=out/name;order=["purchase","original"] if (i+j)%2==0 else ["original","purchase"]
        if not f.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            hidden=[dict(id=q["id"],question=q["question"],grader=q["grader"]) for q in qs]
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in hidden];arms={}
            for a in order:
                tick=perf_counter()
                arms[a]=baseline(backend,qmodel,v60,ps) if a=="original" else strategy(backend,hidden,s,policy)
                arms[a]["wall"]=perf_counter()-tick
            atomic(f,dict(registration=seal,order=order,arms=arms))
        raw=read(f);assert raw["registration"]==seal and raw["order"]==order;receipts[name]=hash_file(f)
        z=details.setdefault(panel,{}).setdefault(str(s),[]);m=report.setdefault(panel,{}).setdefault(str(s),dict(wall=[0.,0.]))
        for j,a in enumerate(("original","purchase")):m["wall"][j]+=raw["arms"][a]["wall"]
        for j,(q,c,r) in enumerate(zip(qs,raw["arms"]["original"]["rows"],raw["arms"]["purchase"]["rows"],strict=True)):
            k=q["id"];assert k==r["id"]==c["problem_id"] and s==r["seed"]==c["seed"]
            call_ledger(c);control=terminal(q,c)
            if previous is not None:assert control==terminal(q,previous[j])
            probes=[v for v in (r["first"],r["second"]) if v]
            g=len(r["initial"])+len(r["native"])+sum(v["generated"] for v in probes)
            sub=r["prompt"]+(r["ctx"] if r["use"] else 0)+sum(v["submitted"] for v in probes)
            assert g==r["gen"] and sub==r["sub"]
            ch=[int(grade_answer(r["text"],q["answer"],q["grader"]).correct),g,g+sub]
            z.append(dict(id=k,control=control,candidate=ch,bought=bool(r["use"]),forecast=pred[f"{s}/{r['use']}"],
                          initial_matches=c["original_state"]["reasoning"][:128]==r["initial"]))
        print(name,flush=True)
    for panel,ss in details.items():
        for s,rs in ss.items():
            a=np.array([r["candidate"] for r in rs]);o=np.array([r["control"] for r in rs]);n=len(rs)
            p=np.array([r["forecast"] for r in rs]);idx=np.random.default_rng(103313).integers(n,size=(20000,n))
            ca=a[idx].sum(axis=1);co=o[idx].sum(axis=1)
            ci=np.column_stack([100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])])
            report[panel][s].update(n=n,original=o.sum(axis=0).tolist(),candidate=a.sum(axis=0).tolist(),buys=sum(r["bought"] for r in rs),
                paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist(),wape=(100*abs(p-a[:,1:]).sum(axis=0)/a[:,1:].sum(axis=0)).tolist())
    atomic(out/"VERIFIED.json",dict(independent=False,role="prospectively frozen development" if role=="math" else "exposed development",
          registration=seal,by_panel=report,receipts=receipts,rows=details))
    print(report)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root,sys.argv[2])
