"""Fit an option posterior from intermediate native layers and two paid entry reads."""
from collections import Counter,defaultdict
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from audit_original_replacement import original_rows
from combine_native_rotation_evidence import centered,evidence
from fit_matched_native_rotation import bias_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prefix_layer_readout import DEPTHS,option_scores
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_controller.state import State


def aligned_score(backend,short,c,n):
    st=State.from_dict(c["original_state"]);length=n["length"]
    truncated=tuple(st.reasoning[:length])
    forced=truncated[:-1]+(backend.think_end,)
    for ids in dict.fromkeys([forced,truncated] if length<len(st.reasoning) else [truncated,forced]):
        if length<len(st.reasoning) and ids!=forced:continue
        reason="think_end" if ids[-1]==backend.think_end else st.finish_reason
        new=replace(st,reasoning=ids,text=backend.tokenizer.decode(list(ids),skip_special_tokens=True),finish_reason=reason)
        context=short.complete_state_input(backend,new)+backend.encode("\n\nFinal answer: "+r"\boxed{")
        vals=options(st.question);suffixes=[backend.encode(x+"}") for x in vals]
        scores,submitted=option_scores(backend.model,context,suffixes)
        delta=float(np.max(np.abs(np.array(scores["28"])-n["readout"]["scores"])))
        if delta<1.e-4 and submitted==n["readout"]["submitted"]:
            return scores,delta
    raise ValueError(f"Could not reconstruct final scores at {c['problem_id']}/{c['seed']}")


def acquire(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    parent=root/"short-option-rotation-development";out=parent/"layer-posterior";out.mkdir(exist_ok=True)
    hist=root/"native-layer-readout-development";old=read(hist/"AUDIT.json")
    qmodel,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    reg0=checked_batch(hist/"REGISTRATION.json",old["registration"])
    assert reg0["model"]==binding["files"] and reg0["runner"]==hash_file(Path(option_scores.__code__.co_filename))
    original,_=original_rows(root);matched=read(parent/"MATCHED_NATIVE_TRANSFER.json")
    entry=read(parent/"ENTRY_GATE.json");ds={}
    for rel,h in entry["training_receipts"].items():ds.update(checked_batch(parent/rel,h)["rows"])
    grouped={};bank={}
    for group,name in zip(("old","fresh"),PANELS,strict=True):
        for q in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()):bank[q["id"]]=q;grouped[q["id"]]=group
    d=root/"arc-author-train-numeric-development";info=read(d/"AUDIT.json")["panels"]["ARC-Challenge"]
    assert hash_file(d/info["file"])==info["roster_sha256"]
    for q in map(json.loads,(d/info["file"]).read_text().splitlines()):bank[q["id"]]=q;grouped[q["id"]]="ARC"
    short={}
    for rel,h in matched["receipts"].items():
        if rel.startswith("source-"):
            for n in checked_batch(parent/"matched-prefixes"/rel,h)["rows"]:short[n["id"],n["seed"]]=n
    live=read(parent/"live-complete/AUDIT.json")
    for rel,h in live["receipts"].items():
        for row in checked_batch(parent/rel,h)["rows"]:
            short[row["id"],row["seed"]]=row["native"];ds.setdefault(row["id"],row["entry"])
    oldscores={}
    for panel in ("old","fresh","ARC-Challenge"):
        for rel,h in old["receipts"][panel].items():
            for r in checked_batch(hist/panel/rel,h)["rows"]:oldscores[r["id"],r["seed"]]=r
    assert len(short)==238
    reg=out/"REGISTRATION.json";seal=dict(runner=hash_file(Path(__file__)),parent=hash_file(parent/"MATCHED_NATIVE_TRANSFER.json"),
        live=hash_file(parent/"live-complete/AUDIT.json"),layers=hash_file(hist/"AUDIT.json"),entry=hash_file(parent/"ENTRY_GATE.json"),
        model=binding["files"],q=qmodel.sha256,depths=list(DEPTHS),
        scope="Capture four layer readouts for the same early native state. Reuse hashed scores when final-layer scores, generation length and submitted tokens match exactly within 1e-4. All features available from the paid numeric readout and two paid question-only permutations. Fit conditional multinomial choice on MMLU with and without intermediate layers; no ARC tuning.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=hash_file(reg);backend=None;receipts={};rows=defaultdict(list);keys=sorted(short)
    for i in range(0,len(keys),16):
        subset=keys[i:i+16];path=out/f"layers-{i:03}.json"
        if not path.exists():
            batch=[];start=perf_counter()
            for k in subset:
                n=short[k];prior=oldscores[k];scores=prior["scores"]
                diff=float(np.max(np.abs(np.array(scores["28"])-n["readout"]["scores"])))
                reused=prior["prefix_gen"]==n["length"] and prior["submitted"]==n["readout"]["submitted"] and diff<1e-4
                if not reused:
                    if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                    scores,diff=aligned_score(backend,v60.short,original[k],n)
                batch.append(dict(id=k[0],seed=k[1],scores=scores,error=diff,reused=bool(reused)))
            atomic(path,dict(registration=digest,rows=batch,seconds=perf_counter()-start))
        b=read(path);assert b["registration"]==digest
        receipts[path.name]=hash_file(path)
        for key,r in zip(subset,b["rows"],strict=True):
            k,s=key;assert (r["id"],r["seed"])==key
            q=bank[k];vals=options(q["question"]);n=short[key];c=original[key]
            target=np.array([int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in vals])
            assert target.sum()==1 and len(vals)==4
            gen=n["gen"]+2;total=gen+n["sub"]+sum(v["submitted"] for v in ds[k][:2])
            rows[grouped[k]].append(dict(id=k,seed=s,scores=r["scores"],draws=ds[k],target=target,
                gen=gen,total=total,original=int(c["correct"]),cg=c["output_tokens"],ct=c["input_tokens_submitted"]+c["output_tokens"],
                reused=r["reused"],error=r["error"]))
    return rows,receipts,out


def matrix(row,bias,deep):
    prior=evidence(row["draws"][:2],bias);scores=row["scores"]
    vectors=[centered(scores["28"]),prior,np.array(scores["28"])-np.mean(scores["28"])]
    if deep:
        for d in ("14","21","25"):
            v=np.asarray(scores[d]);vectors.extend((centered(v),v-v.mean()))
    return np.stack(vectors,axis=1)


def fit(train,deep):
    bias=bias_for(train);x=np.stack([matrix(r,bias,deep) for r in train])
    scale=np.maximum(.001,np.sqrt(np.mean(x*x,axis=(0,1))))
    x/=scale;target=np.stack([r["target"] for r in train]);keys=np.array([r["id"] for r in train]);ids=np.unique(keys)
    heads=[]
    for j in range(5):
        ct=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True));w=np.array([ct[k]/2 for k in keys])
        def loss(b):
            z=x@b;normal=logsumexp(z,axis=1);pr=np.exp(z-normal[:,None])
            return w@(normal-(target*z).sum(axis=1))+2*(b@b),np.einsum("n,ni,nij->j",w,pr-target,x)+4*b
        opt=minimize(loss,np.zeros(x.shape[-1]),jac=True,method="L-BFGS-B")
        assert opt.success,opt.message
        heads.append(opt.x.tolist())
    return dict(deep=deep,bias=bias.tolist(),scale=scale.tolist(),heads=heads)


def estimate(r,model):
    x=matrix(r,np.asarray(model["bias"]),model["deep"])/model["scale"]
    logits=x@np.mean(model["heads"],axis=0)
    return logits


def assess(rows,model):
    by=defaultdict(Counter);choices={}
    for r in rows:
        pred=estimate(r,model);i=int(pred.argmax());h=int(r["target"][i])
        s=by[str(r["seed"])];s.update(n=1,correct=h,gen=r["gen"],total=r["total"],original=r["original"],original_gen=r["cg"],original_total=r["ct"])
        choices[f'{r["id"]}/{r["seed"]}']=i
    return dict(stats=by,choices=choices)


def run(root):
    groups,receipts,out=acquire(root);results={};models={}
    for target,test in groups.items():
        train=[r for n in ("old","fresh") if n!=target for r in groups[n]]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        results[target]={}
        for name,deep in (("last_plus_entry",False),("layers_plus_entry",True)):
            m=fit(train,deep);results[target][name]=assess(test,m)
            if target=="ARC":models[name]=m
    atomic(out/"AUDIT.json",dict(independent=False,registration=hash_file(out/"REGISTRATION.json"),
        receipts=receipts,models=models,groups=results,wall_seconds=None,
        new_layer_captures=sum(not r["reused"] for rs in groups.values() for r in rs),
        max_last_layer_score_error=max(r["error"] for rs in groups.values() for r in rs),
        scope="Compare only the extra layer feature columns at identical price and token bill. Same numeric and letter tokens were already acquired. Replacing the returned value is deterministic. Incremental forward projection time must be counted in a live policy run. Source panels hold out both seeds; ARC is development outside training."))
    print({t:{name:[s["correct"] for s in a["stats"].values()] for name,a in v.items()} for t,v in results.items()})


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
