"""Regrade capped native action continuations and native final-answer streams on paired source controls."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from audit_original_replacement import call_ledger
from collect_sciq_word_reviews import bind, register, roster
from fit_range_original_pairs import ROOT, SEEDS, train_bank, terminal
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import lines
from voc_baseline.grading import extract_answer, grade_answer
from voc_baseline.inference import Generation, derived_seed

FINAL_CAPS=(0,32,96,160)
PATHS=("initial128","action64","full_action")


def source(root):
    folder=root/ROOT;src=folder/"sciq";parent=folder/"range-training-mixed/original-pairs"
    bank={q["id"]:q for q in lines(src/"train.jsonl")+roster(src/"word-numbers","training")+lines(folder/"range-training-mixed/training.jsonl")}
    refs={}
    for name,h in read(src/"paired/AUDIT.json")["receipts"].items():
        if name.startswith("pilot/"):refs["pilot-"+Path(name).name]=(src/name,h,"arms")
    for tag,d,field in [("paired",parent,"arms"),("stratified",parent/"stratified","arm")]:
        for n,h in read(d/"AUDIT.json")["receipts"].items(): refs[tag+"-"+n]=(d/n,h,field)
    return bank,refs


def inputs(c,mode,b):
    st=c["original_state"];raw=c["raw"];prompt=st["prompt"];ids=st["reasoning"];co=raw.get("continuation")
    g=len(ids);sub=len(prompt)
    if mode=="initial128":
        ids=ids[:128];g=len(ids)
        prefix=prompt+ids
        same=(len(ids)==len(st["reasoning"]) and co is None)
    elif co is None:
        prefix=prompt+ids;same=True
    else:
        whole=co["token_ids"];prior=raw["intervention_prefix_token_ids"]
        ctx=prior[:len(prior)-len(whole)]
        ids=whole[:64] if mode=="action64" else whole
        prefix=ctx+ids;sub+=len(ctx);g+=len(ids);same=len(ids)==len(whole)
    reason="think_end" if ids and ids[-1]==b.think_end else "length"
    suffix=b.finalization_suffix(Generation([], "",reason,0))
    if same:
        assert suffix==raw["finalization_token_ids"]
    return prefix+suffix,g,sub,same


def evaluate_batch(b,qs,cs):
    artifacts={};seconds={}
    for path in PATHS:
        reqs=[];ix=[];gen={};ctxs=[]
        tick=perf_counter()
        for i,c in enumerate(cs):
            raw=c["raw"];ctx,g,sub,same=inputs(c,path,b);ctxs.append((ctx,g,sub,same))
            if same:
                z=raw["answer"];gen[i]=(z["token_ids"][:max(FINAL_CAPS)],z["finish_reason"] if len(z["token_ids"])<=max(FINAL_CAPS) else "length")
            else:
                seed=(derived_seed(c["seed"],c["problem_id"],"capped-native-answer") if path=="initial128"
                      else derived_seed(raw["seed"],raw["state_id"],"answer"))
                reqs.append((ctx,max(FINAL_CAPS),seed,False));ix.append(i)
        for i,z in zip(ix,b.generate_many(reqs) if reqs else [],strict=True):
            gen[i]=(z.token_ids,z.finish_reason)
        for i,(q,c) in enumerate(zip(qs,cs,strict=True)):
            ctx,g,sub,same=ctxs[i];ids,finish=gen[i];vals=options(q["question"])
            paths=artifacts.setdefault(q["id"],{})
            # Identical native context and terminal stream on STOP can use the exact same scored readouts.
            if path=="full_action" and paths["action64"]["same"]:
                paths[path]=paths["action64"];continue
            result={}
            for cap in FINAL_CAPS:
                kept=ids[:cap];text=b.tokenizer.decode(kept,skip_special_tokens=True)
                done=len(ids)<=cap and finish in ("eos","think_end")
                explicit=extract_answer(text) is not None and r"\boxed{" in text
                picker=None
                if not (done or explicit):
                    forced=ctx+kept+b.encode("\n\nFinal answer: "+r"\boxed{")
                    picker=readout(b,scorer_for(b),forced,[b.encode(v+"}") for v in vals],vals)
                    text=r"\boxed{"+vals[picker["choice"]]+"}"
                gg=g+len(kept)+(picker["generated"] if picker else 0)
                submitted=sub+(len(ctx) if cap else 0)+(picker["submitted"] if picker else 0)
                result[str(cap)]=dict(text=text,gen=gg,total=gg+submitted,readout=picker,kept=len(kept),done=done,box=explicit)
            paths[path]=dict(same=same,initial_and_action_gen=g,initial_and_action_sub=sub,
                final_prompt=len(ctx),ids=ids,finish=finish,results=result)
        seconds[path]=perf_counter()-tick
    return artifacts,seconds


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,model,plan,_=bind(root);bank,refs=source(root)
    parent=root/ROOT/"range-training-mixed/original-pairs";out=parent/"stratified/capped-tail";out.mkdir(exist_ok=True)
    old,new=train_bank(root)
    pairs={r["id"]:r["outcomes"] for r in old+new}
    for k,z in read(parent/"stratified/AUDIT.json")["by_id"].items():pairs[k]=[[z["outcomes"][str(s)][a] for a in ("fixed16","original")] for s in SEEDS]
    assert len(pairs)==47
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),controls={n:h for n,(_,h,_) in refs.items()},q=model.sha256,
        paths=list(PATHS),final_caps=list(FINAL_CAPS),phase="training components",weight_source=hash_file(parent/"stratified/AUDIT.json"),
        rule="All 47 paired training questions and both seeds. Compare stopping initial reasoning at 128, keeping Q intervention up to 64, and completing it. Hold subsequent native answer cap at 0/32/96/160. Physically generate final text when its input changes; otherwise use matching native tokens. Use a complete box or a naturally ended answer; else pay for fresh numeric scoring of the entire partial context, including all submitted inputs. Reconstructed deployment token costs, component wall only. Report rescue/harm on matched question and seed, distinct source forms, and a cost-constrained model selected without independent labels."))
    backend=None;receipts={};summary={};matrix={};action_count=Counter()
    for name,(f,h,field) in refs.items():
        z=checked_batch(f,h);cs=(z["arms"]["original"] if field=="arms" else z["arm"])["rows"]
        qs=[bank[c["problem_id"]] for c in cs]
        file=out/name
        if not file.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            data,wall=evaluate_batch(backend,qs,cs)
            atomic(file,dict(registration=seal,source=h,rows=data,seconds=wall))
        got=read(file);assert got["registration"]==seal and got["source"]==h
        receipts[name]=hash_file(file)
        for q,c in zip(qs,cs,strict=True):
            k=q["id"];s=c["seed"];fix,orig=pairs[k][SEEDS.index(s)]
            call_ledger(c);assert terminal(q,c)==orig
            cell=matrix.setdefault(k,{});assert str(s) not in cell
            row=dict(fixed16=fix,original=orig,action=c["original_action"],variants={});cell[str(s)]=row
            double=all(f[0]<o[0] for f,o in pairs[k])
            if double:action_count[c["original_action"]]+=1
            for path in PATHS:
                a=got["rows"][k][path]
                for cap in FINAL_CAPS:
                    v=a["results"][str(cap)];tag=f"{path}.{cap}";ro=v["readout"]
                    gen=a["initial_and_action_gen"]+min(cap,len(a["ids"]))+(ro["generated"] if ro else 0)
                    total=gen+a["initial_and_action_sub"]+(a["final_prompt"] if cap else 0)+(ro["submitted"] if ro else 0)
                    assert [gen,total]==[v["gen"],v["total"]]
                    hit=int(grade_answer(v["text"],q["answer"],q["grader"]).correct);row["variants"][tag]=[hit,gen,total]
                    st=summary.setdefault(tag,{}).setdefault(str(s),Counter());st.update(n=1,correct=hit,gen=gen,total=total,
                        rescued=int(double and hit),kept_original_correct=int(orig[0] and hit),spoiled=int(orig[0] and not hit),
                        fixed=int(not orig[0] and hit),readouts=int(bool(ro)))
        print(name,flush=True)
    assert len(matrix)==47 and all(len(v)==2 for v in matrix.values())
    atomic(out/"AUDIT.json",dict(independent=False,training_only=True,registration=seal,receipts=receipts,by_seed=summary,
        double_rescue_original_action=action_count,matrix=matrix))
    print("original rescue actions",action_count)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
