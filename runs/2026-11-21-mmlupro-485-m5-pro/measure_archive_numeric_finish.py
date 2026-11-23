"""Generate a bounded numerical conclusion on the same 64 historical paid prefixes."""
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
import freeze_abstention_budget as train
from audit_range_fallback import solve
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_finalization_cue_development import SUFFIXES
from voc_baseline.data import Problem
from voc_baseline.inference import Generation,derived_seed


def run(root):
    parent=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/draft64"
    out=parent/"numeric";out.mkdir(exist_ok=True)
    prior=read(parent/"REGISTRATION.json");ids=prior["ids"];seeds=prior["seeds"]
    cap=96; cue=SUFFIXES["equation_cue"]
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),draft=hash_file(parent/"AUDIT.json"),
        roster=hash_file(parent/"REGISTRATION.json"),cue=cue,cap=cap,
        scope="Same exposed, preselected 64 questions; measured alternative, no threshold selection. Reuse recorded native 256-or-earlier prefix, finalize with the historical equation cue, generate at most 96 tokens. Score its exact standalone answer. Separately if its numeric prediction is off-menu pay the previously measured two rotations on the original draft, including both full input contexts and canonical emission. Report only new component wall; prefix and fallback reconstructed, no end-to-end timing."))
    qs={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines())}
    native={}
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        p=Path(name);assert hash_file(p)==h
        d=read(p);s=d["seed"]
        for k,old,original in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k in ids:
                row=original if old["route"] in ("projected","two_projected") else old
                native[k,s]=(row["original_state"],original)
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mathqa_extension_submitted_tokens import native_input
    _,_,plan,_=bind(root);backend=None;receipts={};res={}
    menu=np.zeros((2,len(ids),3),int);ref=menu.copy()
    for j,s in enumerate(seeds):
        stats={arm:np.zeros(3,int) for arm in ("raw","rescued","original")}
        calls=0;wall=0.
        for off in range(0,len(ids),8):
            keys=ids[off:off+8];f=out/f"{off//8}-{s}.json"
            if not f.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                tick=perf_counter();req=[]
                for k in keys:
                    st,_=native[k,s]
                    ctx=st["prompt"]+st["reasoning"]+backend.finalization_suffix(Generation([],"",st["finish_reason"],0.))+backend.encode(cue)
                    req.append((ctx,cap,derived_seed(s,k,"archive-budget-equation96"),False))
                ans=backend.generate_many(req)
                rows={k:dict(text=r.text,ids=r.token_ids,finish=r.finish_reason,submitted=len(x[0])) for k,r,x in zip(keys,ans,req,strict=True)}
                atomic(f,dict(registration=seal,rows=rows,seconds=perf_counter()-tick))
            batch=read(f);assert batch["registration"]==seal
            wall+=batch["seconds"];receipts[f.name]=hash_file(f)
            prior_file=parent/f.name; assert hash_file(prior_file)==read(parent/"AUDIT.json")["receipts"][f.name]
            reads=read(prior_file)["rows"]["true"]
            from tokenizers import Tokenizer
            tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
            for i,k in enumerate(keys,off):
                a=batch["rows"][k];st,r=native[k,s];q=qs[k];problem=Problem(k,q["question"],q["answer"],q["grader"])
                hit,g0=legacy.regrade(r,problem);original=np.array([hit,g0,g0+native_input(r)],int)
                g=len(st["reasoning"])+len(a["ids"]);t=g+len(st["prompt"])+a["submitted"]
                raw=np.array([int(legacy.prior.short.score(problem,a["text"])),g,t]);resc=raw.copy()
                opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                legal=any(legacy.prior.short.score(Problem(k,q["question"],value,q["grader"]),a["text"]) for value in opts)
                if not legal:
                    d=reads[k]["draws"];idx=int(np.mean([np.array(z["logits"])[np.argsort(z["order"])] for z in d],axis=0).argmax())
                    text=r"\boxed{"+opts[idx]+"}"
                    delta=sum(z["generated"] for z in d)+len(tokenizer.encode(text,add_special_tokens=False).ids)
                    resc=np.array([int(legacy.prior.short.score(problem,text)),g+delta,t+delta+sum(z["submitted"] for z in d)])
                    calls+=1
                for name,v in (("raw",raw),("rescued",resc),("original",original)):stats[name]+=v
                menu[j,i]=resc;ref[j,i]=original
        res[str(s)]=dict(totals={k:v.tolist() for k,v in stats.items()},rescues=calls,component_seconds=wall)
    oracle=solve(menu,ref,ref.sum(axis=1),ref.sum(axis=1)[:,0]+1)
    atomic(out/"AUDIT.json",dict(registration=seal,by_seed=res,receipts=receipts,oracle=oracle,independent=False))
    print(res,oracle)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
