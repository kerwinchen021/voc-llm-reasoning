"""Physically dispatch all chosen actions and reconcile the source-frozen common-menu policy."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_original_replacement import call_ledger
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import ACTIONS,REL,fixed_outcome
from collect_sciq_word_reviews import bind,register
from fit_common_menu_q import predict,choose
from measure_native_budget_split import convert
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels,run_batch
from stage_range_training import lines
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed


def natural(b,qs,seed):
    prompts=[b.prepare(q["question"]) for q,_ in qs]
    req=[(p,64 if i==1 else 128,derived_seed(seed,q["id"],"checkpoint"),True)
         for p,(q,i) in zip(prompts,qs,strict=True)]
    init=b.generate_many(req)
    ctxs=[p+d.token_ids+b.finalization_suffix(d) for p,d in zip(prompts,init,strict=True)]
    req=[(ctx,160 if i==1 else 96,derived_seed(seed,q["id"],"capped-native-answer"),False) for ctx,(q,i) in zip(ctxs,qs,strict=True)]
    answers=b.generate_many(req)
    rows={}
    for (q,i),p,ctx,d,ans,request in zip(qs,prompts,ctxs,init,answers,req,strict=True):
        v=convert(b,q["question"],d.token_ids,ctx,ans,request[1],{"prompt":len(p)})
        rows[q["id"]]=dict(action=i,initial=d.token_ids,answer=ans.token_ids,prompt=len(p),ctx=len(ctx),result=v)
    return rows


def act(b,v60,original,short,policy,qs,seed):
    questions=[q["question"] for q in qs]
    codes=choose(predict(policy["model"],questions),policy["price"],questions)
    rows={}
    for group in ([0],[1,2],[3]):
        items=[(q,int(i)) for q,i in zip(qs,codes,strict=True) if i in group]
        if not items:continue
        if group==[1,2]:
            rows.update(natural(b,items,seed));continue
        ps=[(Problem(q["id"],q["question"],"-987654321",q["grader"]),seed) for q,_ in items]
        if group==[0]:
            for row in run_batch(b,v60.short,ps,short):
                rows[row["id"]]=dict(action=0,raw=row)
        else:
            for row in baseline(b,original,v60,ps)["rows"]:
                rows[row["problem_id"]]=dict(action=3,raw=row)
    assert len(rows)==len(qs)
    return rows


def outcome(q,r):
    i=r["action"]
    if i==0:return fixed_outcome(r["raw"],q)
    if i==3:
        c=r["raw"];call_ledger(c)
        text=(c["raw"].get("answer") or {}).get("text","");g=c["output_tokens"];t=g+c["input_tokens_submitted"]
    else:
        v=r["result"];text=v["text"];probe=v["readout"]
        g=len(r["initial"])+len(r["answer"])+(probe["generated"] if probe else 0)
        t=g+r["prompt"]+r["ctx"]+(probe["submitted"] if probe else 0)
        assert g==v["gen"] and t==v["total"]
    return [int(grade_answer(text,q["answer"],q["grader"]).correct),g,t]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,orig,plan,short=bind(root)
    split=root/ROOT/REL;study=split/"common-menu";out=study/"live";out.mkdir(exist_ok=True)
    policy=read(study/"FROZEN.json")
    known=set(read(study/"TRAINING.json")["rows"])|set(short["training_ids"])
    bank={q["id"]:q for q in lines(split.parent/"prospective-math/cohort.jsonl")}
    for _,qs,_,_,_ in panels(root,word).values():bank.update({q["id"]:q for q in qs})
    assert len(bank)==80 and known.isdisjoint(bank)
    alternatives=split/"source-q/alternatives/AUDIT.json"
    native=read(alternatives)["rows"];fixed=read(word/"resume16-live/AUDIT.json")["paired"]
    controls=[split.parent/"prospective-math/live/VERIFIED.json",split.parent/"science-live/VERIFIED.json"]
    seal=register(out/"REGISTRATION.json",dict(frozen=hash_file(study/"FROZEN.json"),runner=hash_file(Path(__file__)),
        controls={p.parent.name:hash_file(p) for p in controls},alternatives=hash_file(alternatives),
        scope="Complete policy on 80 exposed development questions. Time feature computation, action selection, dispatch, generation and all paid reads. Compare archived same-batch Original70 measurements from the preceding window. Reconcile with measured action replay and grade raw outputs using real gold after execution."))
    b=None;receipts={};by_panel={}
    for path in controls:
        audit=read(path)
        for name,h in audit["receipts"].items():
            panel=name.rsplit("-",2)[0];seed=Path(name).stem.rsplit("-",1)[1];seed_i=int(seed)
            old=checked_batch(path.parent/name,h)["arms"]["original"];qs=[bank[r["problem_id"]] for r in old["rows"]]
            dest=out/name
            if not dest.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                hidden=[{k:q[k] for k in ("question","id","grader")} for q in qs]
                tick=perf_counter();result=act(b,v60,orig,short,policy,hidden,seed_i)
                atomic(dest,dict(registration=seal,rows=result,seconds=perf_counter()-tick))
            raw=read(dest);assert raw["registration"]==seal;receipts[name]=hash_file(dest)
            d=by_panel.setdefault(panel,{}).setdefault(seed,dict(rows=[],wall=[0.,0.]))
            d["wall"][0]+=old["wall"];d["wall"][1]+=raw["seconds"]
            for q in qs:
                k=q["id"];r=raw["rows"][k];i=r["action"];o=native[panel][k][seed][2]
                alt=(fixed[panel][seed][k][1::2] if i==0 else o if i==3 else native[panel][k][seed][i-1])
                result=outcome(q,r)
                fc=policy["model"]["action_cost_by_seed"][SEEDS.index(seed_i)][i]
                d["rows"].append(dict(id=k,action=ACTIONS[i],candidate=result,original=o,replay=alt,forecast=fc))
            print(name,flush=True)
    for seeds in by_panel.values():
        for r in seeds.values():
            rows=r["rows"];a,o,p,fc=[np.array([z[k] for z in rows]) for k in ("candidate","original","replay","forecast")]
            n=len(rows);ix=np.random.default_rng(103313).integers(n,size=(20000,n))
            ca=a[ix].sum(axis=1);co=o[ix].sum(axis=1)
            intervals=np.column_stack([100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])])
            r.update(n=n,candidate=a.sum(axis=0).tolist(),original=o.sum(axis=0).tolist(),replay=p.sum(axis=0).tolist(),
                changed_vs_replay=np.sum(a!=p,axis=0).tolist(),counts=dict(Counter(z["action"] for z in rows)),
                wape=(100*np.abs(fc-a[:,1:]).sum(axis=0)/a[:,1:].sum(axis=0)).tolist(),
                paired95=np.quantile(intervals,[.025,.975],axis=0).T.tolist())
    atomic(out/"VERIFIED.json",dict(registration=seal,independent=False,by_panel=by_panel,receipts=receipts))
    print({panel:[ss[str(s)]["candidate"] for s in SEEDS] for panel,ss in by_panel.items()})

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
