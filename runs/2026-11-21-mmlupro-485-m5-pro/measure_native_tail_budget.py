"""Truncate the exact Original70 next call(s), retaining natural finalization and Q action."""
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_range_fallback import solve
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_extension_submitted_tokens import native_input
from voc_baseline.data import Problem
from voc_baseline.grading import extract_answer
from voc_baseline.inference import Generation


CAPS=(96,224,384)


def at_cap(backend,row,cap,offered):
    """Only consume the native calls until cap. Full reference is returned only on completion."""
    st=row["original_state"];raw=row["raw"];prim=st["prompt"];reason=st["reasoning"]
    g=len(reason);submitted=len(prim);left=cap;phase="answer"
    if raw["action"]=="STOP":
        ctx=prim+reason
    else:
        cont=raw["continuation"];ids=cont["token_ids"];ctx=raw["intervention_prefix_token_ids"]
        entry=ctx[:len(ctx)-len(ids)];assert entry+ids==ctx
        keep=ids[:left];g+=len(keep);submitted+=len(entry);left-=len(keep)
        if len(keep)<len(ids) or left==0:
            suffix=backend.finalization_suffix(Generation([],"",cont["finish_reason"] if len(keep)==len(ids) else "length",0.))
            ctx=entry+keep+suffix;phase="intervention"
    if phase=="answer":
        ctx=ctx+raw["finalization_token_ids"];ids=raw["answer"]["token_ids"]
        if left:
            kept=ids[:left];g+=len(kept);submitted+=len(ctx)
            if len(kept)==len(ids):
                assert g==row["output_tokens"] and submitted==native_input(row)
                return dict(phase="complete",text=raw["answer"]["text"],gen=g,total=g+submitted,read=None)
            text=backend.tokenizer.decode(kept,skip_special_tokens=True)
            if r"\boxed{" in text and "}" in text.rsplit(r"\boxed{",1)[-1]:
                extracted=extract_answer(text)
                try:literal=Fraction(str(extracted).replace(",",""))
                except (ValueError,ZeroDivisionError):literal=None
                if literal in map(Fraction,offered):
                    return dict(phase="boxed",text=text,gen=g,total=g+submitted,read=None)
            ctx+=kept
    r=readout(backend,scorer_for(backend),ctx+backend.encode(CUE),[backend.encode(v+"}") for v in offered],offered)
    g+=r["generated"];submitted+=r["submitted"]
    return dict(phase=phase,text=r"\boxed{"+offered[r["choice"]]+"}",gen=g,total=g+submitted,read=r)


def run(root):
    parent=study_dir(root);out=parent/"native-tail";out.mkdir(exist_ok=True)
    reg=read(parent/"REGISTRATION.json");ids=reg["training"];seeds=reg["seeds"]
    src=legacy.OUTPUT/"AUDIT.json";roster=legacy.ROOT/"cohort896.jsonl"
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),source=hash_file(src),roster=hash_file(roster),
        parent=hash_file(parent/"REGISTRATION.json"),seeds=seeds,caps=list(CAPS),
        scope="All 256 training items. From the original measured native prefix keep the actual Original70 action, prompts, sub-batch outputs, and native sampled tokens up to 96/224/384 additional generated tokens shared between intervention and finalization. If the full native action completes or a completed offered numeric box is present return its observed text; otherwise physically score the five literal options at this exact partial context. Charge all consumed base calls and entire fresh candidate scoring call. Separate component scoring and historical generation; no pipeline wall claim. Direct fixed caps and label-aware shared preallocation ceiling vs full Original70. No reserved transfer items."))
    questions={q["id"]:q for q in map(json.loads,roster.read_text().splitlines()) if q["id"] in ids}
    refs={}
    for name,h in read(src)["batch_hashes"].items():
        p=Path(name);assert hash_file(p)==h
        for r in read(p)["arms"]["original70"]["rows"]:
            if r["problem_id"] in questions:refs[r["problem_id"],r["seed"]]=r
    assert len(refs)==512
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;receipts={};per={}
    a={str(c):np.zeros((2,len(ids),3),int) for c in CAPS};o=np.zeros((2,len(ids),3),int)
    for j,s in enumerate(seeds):
        for off in range(0,len(ids),8):
            keys=ids[off:off+8];f=out/f"{off//8:02d}-{s}.json"
            if not f.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                tick=perf_counter();rows={}
                for k in keys:
                    q=questions[k];ref=refs[k,s];assert ref["original_state"]["question"]==q["question"]
                    opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    rows[k]={str(c):at_cap(b,ref,c,opts) for c in CAPS}
                atomic(f,dict(registration=seal,rows=rows,read_and_replay_seconds=perf_counter()-tick))
            d=read(f);receipts[f.name]=hash_file(f);assert d["registration"]==seal
            for i,k in enumerate(keys,off):
                q=questions[k];p=Problem(k,q["question"],q["answer"],q["grader"]);ref=refs[k,s]
                hit,g=legacy.regrade(ref,p);o[j,i]=[hit,g,g+native_input(ref)]
                for c,z in d["rows"][k].items():
                    a[c][j,i]=[int(legacy.prior.short.score(p,z["text"])),z["gen"],z["total"]]
        print(s,"complete",flush=True)
    orig=o.sum(axis=1);ix=np.random.default_rng(103313).integers(len(ids),size=(12000,len(ids)))
    for c,v in a.items():
        totals=v.sum(axis=1);cis=[];switches=[]
        for j in range(2):
            ca=v[j,ix].sum(axis=1);co=o[j,ix].sum(axis=1);delta=v[j,:,0]-o[j,:,0]
            cis.append(np.quantile(np.c_[100*(ca[:,0]-co[:,0])/len(ids),100*(1-ca[:,1:]/co[:,1:])],[.025,.975],axis=0).T.tolist())
            switches.append([int((delta>0).sum()),int((delta<0).sum())])
        per[c]=dict(totals=totals.tolist(),paired95=cis,wins_losses=switches,
                    before_inference_oracle=solve(v,o,orig,orig[:,0]+1))
    atomic(out/"AUDIT.json",dict(registration=seal,original=orig.tolist(),by_cap=per,receipts=receipts,independent=False))
    print({c:v["totals"] for c,v in per.items()})


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
