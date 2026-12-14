"""Train a five-head post-first-draft policy from matched phase-one and phase-two receipts."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from fit_action_training_phase1 import folds, phase1_data
from fit_sequential_short_vote import observe
from fit_short_repair_value import data as local_data,fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc

PRICES=(0., .0625, .125, .25, .5, 1., 2., 4., 8., 16.)
SEEDS=(103303,103307)


def row(q,source,first,rep,control):
    def hit(v):return int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct)
    assert (rep is not None)==(first["readout"] is not None)
    cheap=np.array([hit(first["value"]),first["gen"],first["gen"]+first["sub"]])
    repaired=cheap.copy()
    if rep:
        ro=rep["readout"] or {}
        assert rep["gen"]==len(rep["ids"])+ro.get("generated",0) and rep["sub"]==rep["prompt_len"]+ro.get("submitted",0)
        repaired+=np.array([0,rep["gen"],rep["gen"]+rep["sub"]]);repaired[0]=hit(rep["value"])
    full=np.array([int(control["correct"]),control["output_tokens"],control["output_tokens"]+control["input_tokens_submitted"]])
    restart=cheap+full;restart[0]=full[0]
    return dict(id=q["id"],panel=source,seed=control["seed"],control=full,x=observe(q["question"],first),
                v=np.stack([cheap,repaired,restart]),allowed=rep is not None)


def join(study,one,two,smoke=False):
    a,b=read(one/"AUDIT.json"),read(two/"AUDIT.json")
    tag=b["binding"]
    assert tag["phase1_audit"]==portable_voc.hash_file(one/"AUDIT.json") and tag["phase1_binding"]==a["binding"]
    assert b["cpu_smoke"] is smoke and a["cpu_smoke"] is smoke
    for audit,directory in ((a,one),(b,two)):
        m=read(directory/"manifest.json")
        assert m["status"]=="complete" and audit["receipts"]==m["receipts"] and m["binding"]==audit["binding"]
    assert set(a["receipts"])==set(b["receipts"]) and len(b["receipts"])==(1 if smoke else 32)
    if smoke:
        from zipfile import ZipFile
        import json
        with ZipFile(study/"panfeng-action-training-phase1.zip") as z:
            raw=z.read("study/old-smoke.jsonl")
        from hashlib import sha256
        assert sha256(raw).hexdigest()==a["binding"]["roster"]
        q=json.loads(raw);bank={q["id"]:q}
    else:
        assert a["binding"]["device"]=="cuda"
        roster,_=phase1_data(study,one);bank={q["id"]:q for q,_,_ in roster}
    out=[];keys=set()
    for name in sorted(a["receipts"]):
        first=checked_batch(one/"batches"/name,a["receipts"][name]);second=checked_batch(two/"batches"/name,b["receipts"][name])
        assert first["binding"]==a["binding"] and second["binding"]==tag and second["source"]==a["receipts"][name]
        for k,v,c,repair in zip(first["ids"],first["arms"]["short_vote"]["rows"],first["arms"]["original70"]["rows"],second["rows"],strict=True):
            d=v["draws"][0]
            assert k==d["id"]==v["id"]==c["problem_id"]==repair["id"] and repair["first"]==d["value"]
            pair=k,first["seed"]
            assert pair==(k,repair["seed"])==(k,v["seed"])==(k,c["seed"]) and pair not in keys
            keys.add(pair);out.append(row(bank[k],"phase1-MMLU",d,repair["repair"],c))
    for s in set(r["seed"] for r in out):
        vals=sum((r["v"][1] for r in out if r["seed"]==s),np.zeros(3,dtype=int));expected=b["by_seed"][str(s)]
        assert vals.tolist()==[expected[k] for k in ("correct","generated","total")]
    return out


def partition(rows,count,salt):
    by_panel={}
    for r in rows:by_panel.setdefault(r["panel"],set()).add(r["id"])
    assignment={}
    for panel,ids in by_panel.items():
        keys=np.array(sorted(ids));assert not set(keys).intersection(assignment)
        assignment.update(zip(keys,folds(keys,count,salt+"/"+panel),strict=True))
    return np.array([assignment[r["id"]] for r in rows])


def decide(rows,pred,price):
    allowed=np.array([r["allowed"] for r in rows])
    gain=pred[:,:,0]-price*np.maximum(0,pred[:,:,1])
    gain[~allowed,0]=-np.inf
    actions=np.column_stack([np.zeros(len(rows)),gain]).argmax(axis=1)
    forecast=[]
    for i,(r,a) in enumerate(zip(rows,actions,strict=True)):
        extra=max(0.,pred[i,a-1,1])*1024 if a else 0
        forecast.append(float(r["v"][0,1]+extra))
    return actions,forecast


def report(rows,actions,forecasts,per_source):
    result={}
    for r,a,f in zip(rows,actions,forecasts,strict=True):
        key=(r["panel"]+"/" if per_source else "")+str(r["seed"]);s=result.setdefault(key,Counter())
        h,g,t=map(int,r["v"][a]);ch,cg,ct=map(int,r["control"])
        s.update(n=1,correct=h,gen=g,total=t,control_correct=ch,control_gen=cg,control_total=ct,
                 improved=int(h>ch),worsened=int(h<ch),accept=int(a==0),repair=int(a==1),restart=int(a==2),
                 forecast_absolute_error=abs(f-g))
    for s in result.values():s["forecast_wape_pct"]=100*s["forecast_absolute_error"]/s["gen"]
    return result


def tune(rows):
    blocks=partition(rows,4,"tune");dev=[]
    for k in range(4):
        train=[r for r,f in zip(rows,blocks) if f!=k];test=[r for r,f in zip(rows,blocks) if f==k]
        dev.append((test,predict(test,fit(train))))
    trials=[]
    for p in PRICES:
        rr=[];aa=[];ff=[]
        for test,pred in dev:
            acts,fore=decide(test,pred,p);rr.extend(test);aa.extend(acts);ff.extend(fore)
        stats=report(rr,aa,ff,False).values()
        rank=(-max(max(0.,2*s["gen"]/s["control_gen"]-1) for s in stats),
              min(s["correct"]-s["control_correct"] for s in stats),sum(s["correct"] for s in stats),-sum(s["total"] for s in stats))
        trials.append((rank,p))
    return max(trials,key=lambda x:x[0])[1]


def evaluate(rows):
    outer=partition(rows,5,"outer");allrows=[];actions=[];forecasts=[];decisions=[]
    for k in range(5):
        train=[r for r,f in zip(rows,outer) if f!=k];held=[r for r,f in zip(rows,outer) if f==k]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in held)
        p=tune(train);a,f=decide(held,predict(held,fit(train)),p)
        allrows.extend(held);actions.extend(a);forecasts.extend(f)
        decisions.extend(dict(id=r["id"],seed=r["seed"],fold=k,price=p,action=int(act),forecast_gen=fg) for r,act,fg in zip(held,a,f,strict=True))
    return dict(decisions=decisions,by_seed=report(allrows,actions,forecasts,False),
                by_panel=report(allrows,actions,forecasts,True),refit=dict(price=tune(rows),heads=fit(rows)))


def run(root,one,two):
    historical=local_data(root)
    if one:
        rows=join(root/"mmlu-next-action-training",one,two);out=two/"PAIRED_Q.json"
        sources=[one/"AUDIT.json",two/"AUDIT.json"]
    else:
        rows=[r for group in historical.values() for r in group];out=root/"first-short-repair-development/NESTED_PAIRED_Q.json"
        sources=[root/"first-short-repair-development/AUDIT.json"]
    assert len(rows)==(256 if one else 188)
    result=evaluate(rows)
    if one:
        result["transfer"]={}
        for group,held in historical.items():
            assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in held)
            model=result["refit"];a,f=decide(held,predict(held,model["heads"]),model["price"])
            result["transfer"][group]=report(held,a,f,True)
    atomic(out,dict(result,independent=False,source_sha256=[portable_voc.hash_file(s) for s in sources],
        runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Source-stratified nested question validation; both seeds held together. Training targets are paired changes in correctness and generated tokens. Mean of five question-bootstrap heads. Decision price chosen on inner OOF rows under each seed's pooled half-generation budget. Cost forecast includes observed first draw plus predicted incremental generation. Per-source metrics are reported separately. Archived branch totals; end-to-end timing unmeasured."))
    for s,r in result["by_seed"].items():print(s,r["correct"],r["control_correct"],r["gen"],r["control_gen"],round(r["forecast_wape_pct"],2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--phase1",type=Path);p.add_argument("--phase2",type=Path)
    a=p.parse_args()
    if bool(a.phase1)!=bool(a.phase2):p.error("Supply both completed stages together")
    run(a.root.resolve(),a.phase1,a.phase2)
