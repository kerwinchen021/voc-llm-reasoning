"""Measure the other allocation at every frozen development decision and check the shared-arm ceiling."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import portable_voc
from audit_range_fallback import solve
from buy_native_answer import ROOT,SEEDS
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import convert
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import lines
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation,derived_seed


def measure(b,items,original,chosen):
    requests=[];contexts=[];widths=[]
    for q,c in zip(items,original,strict=True):
        width,cap=(64,160) if chosen[q["id"]]["long"] else (128,96)
        st=c["original_state"];prefix=st["reasoning"][:width]
        reason="think_end" if prefix and prefix[-1]==b.think_end else "length"
        ctx=st["prompt"]+prefix+b.finalization_suffix(Generation([],"",reason,0))
        contexts.append(ctx);widths.append(width)
        requests.append((ctx,cap,derived_seed(c["seed"],q["id"],"capped-native-answer"),False))
    rows={}
    for q,c,ctx,width,req,d in zip(items,original,contexts,widths,requests,b.generate_many(requests),strict=True):
        st=c["original_state"];prefix=st["reasoning"][:width]
        v=convert(b,q["question"],prefix,ctx,d,req[1],{"prompt":len(st["prompt"])})
        rows[q["id"]]=dict(width=width,context=len(ctx),initial=len(prefix),prompt=len(st["prompt"]),
                           ids=d.token_ids,finish=d.finish_reason,result=v)
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,_=bind(root)
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    fit=parent/"budget-split/source-q";full=fit/"live";out=fit/"alternatives";out.mkdir(exist_ok=True)
    live=read(full/"VERIFIED.json")
    bank={q["id"]:q for q in lines(parent/"prospective-math/cohort.jsonl")}
    for _,qs,_,_,_ in panels(root,word).values():bank.update({q["id"]:q for q in qs})
    registry=out/"REGISTRATION.json"
    runner=hash_file(Path(__file__))
    # Both arms share the first 64 tokens. A longer measured arm may diverge later.
    first_runner="931d1adfd7daea993814f1f173bb156a10f1689715455729c978ee6ba694913a"
    if registry.exists() and read(registry)["runner"]==first_runner:
        runner=first_runner
    seal=register(registry,dict(runner=runner,actual=hash_file(full/"VERIFIED.json"),
        conversion=hash_file(Path(__file__).with_name("measure_native_budget_split.py")),scope="Complement the observed Q action on all 80 already exposed development questions. Use matching unmodified Original70 prefixes and the same native final-answer seed. Measure the missing branch; compare fixed allocations and label-informed shared choices under per-seed half-generation and nonincreasing total costs. Diagnostic component measurement; no new whole-policy wall."))
    b=None;matrix={};receipts={}
    for name,h in live["receipts"].items():
        chosen=checked_batch(full/name,h)["rows"]
        panel=name.rsplit("-",2)[0];s=Path(name).stem.rsplit("-",1)[1]
        old=parent/("prospective-math/live" if panel=="MathQA" else "science-live")
        raw=checked_batch(old/name,read(old/"VERIFIED.json")["receipts"][name])
        cs=raw["arms"]["original"]["rows"];qs=[bank[c["problem_id"]] for c in cs]
        by_id={r["id"]:r for r in live["by_panel"][panel][s]["rows"]}
        dest=out/name
        if not dest.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            hidden=[{k:q[k] for k in ("id","question")} for q in qs]
            atomic(dest,dict(registration=seal,rows=measure(b,hidden,cs,chosen)))
        data=read(dest);assert data["registration"]==seal;receipts[name]=hash_file(dest)
        for q,c in zip(qs,cs,strict=True):
            k=q["id"];a=data["rows"][k];v=a["result"];row=by_id[k]
            assert chosen[k]["initial"][:64]==c["original_state"]["reasoning"][:64]
            probe=v["readout"];g=a["initial"]+len(a["ids"])+(probe["generated"] if probe else 0)
            sub=a["prompt"]+a["context"]+(probe["submitted"] if probe else 0)
            assert [g,g+sub]==[v["gen"],v["total"]]
            alt=[int(grade_answer(v["text"],q["answer"],q["grader"]).correct),g,g+sub]
            pair=[alt,row["candidate"]] if row["long"] else [row["candidate"],alt]
            matrix.setdefault(panel,{}).setdefault(k,{})[s]=[*pair,row["original"]]
        print(name,flush=True)
    stats={}
    for panel,qs in matrix.items():
        a=np.array([[v[str(s)] for v in qs.values()] for s in SEEDS])
        short,long,control=a[:,:,0],a[:,:,1],a[:,:,2].sum(axis=1)
        stats[panel]=dict(n=len(qs),short=short.sum(axis=1).tolist(),long=long.sum(axis=1).tolist(),original=control.tolist(),
            strict_shared=solve(short,long,control,control[:,0]+1),match_shared=solve(short,long,control,control[:,0]))
    atomic(out/"AUDIT.json",dict(registration=seal,receipts=receipts,by_panel=stats,rows=matrix,seed_order=SEEDS))
    print({k:v["strict_shared"] for k,v in stats.items()})

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
