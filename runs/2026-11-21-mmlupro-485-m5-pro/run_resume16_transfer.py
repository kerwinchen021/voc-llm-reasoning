"""Physically transfer the fixed 16-token delay to three exposed development groups."""
from dataclasses import replace
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences
import numpy as np
import portable_voc
from calibrate_native_end_gap import CAP as INITIAL_CAP
from collect_sciq_word_reviews import bind,register,roster
from measure_native_resume import CAP
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_native_end_gate import gate_sampler
from run_native_entry_dispute_smoke import decide,entry_two
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.state import State


from run_deferred_native_final import capture
from measure_capped_native_read import LIMIT
from run_short_draft_repair import prepare
def run_batch(b,short,ps,model):
    states=capture(b,ps,model["native_threshold"])
    ix=[i for i,(_,forced,_) in enumerate(states) if forced]
    requests=[]
    for i in ix:
        st,_,ordinary=states[i];p,s=ps[i]
        prefix=list(st.prompt+st.reasoning[:-1]) + [ordinary]
        requests.append((prefix,LIMIT-1,derived_seed(s,p.id,"resume-native-64"),True))
    resumes=dict(zip(ix,b.generate_many(requests),strict=True))
    rows=[]
    for i,(st,forced,ordinary) in enumerate(states):
        p,s=ps[i];end=st;extra=0;sub=0
        if forced:
            g=resumes[i];tail=(ordinary,)+tuple(g.token_ids)
            tokens=st.reasoning[:-1]+tail;extra=len(tail)
            sub=len(st.prompt)+len(st.reasoning)
            end=replace(st,reasoning=tokens,text=b.tokenizer.decode(list(tokens),skip_special_tokens=True),finish_reason=g.finish_reason)
        vals=options(p.question)
        context=short.complete_state_input(b,end)+b.encode("\n\nFinal answer: "+r"\boxed{")
        ro=readout(b,scorer_for(b),context,[b.encode(v+"}") for v in vals],vals)
        ds=entry_two(b,p.question);choice,score=decide(model,dict(length=len(end.reasoning),readout=ro),ds)
        gen=len(st.reasoning)+extra+ro["generated"]+sum(d["generated"] for d in ds)
        submitted=len(st.prompt)+sub+ro["submitted"]+sum(d["submitted"] for d in ds)
        rows.append(dict(id=p.id,seed=s,initial=st.to_dict(),ordinary=ordinary,forced=forced,
            suffix=resumes[i].token_ids if forced else [],finish=end.finish_reason,readout=ro,entry=ds,
            choice=choice,score=score,text=r"\boxed{"+vals[choice]+"}",gen=gen,submitted=submitted,
            resubmitted=sub,total=gen+submitted))
    return rows


def panels(root,folder):
    scope=roster(folder,"development")
    studies=prepare(root)[0];sources={}
    for panel in ("ARC-Challenge","ARC-Easy"):
        ref=root/"arc-short-vote-development";au=read(ref/"AUDIT.json")
        for n,group in sorted(studies[panel].items()):
            raw=checked_batch(ref/"batches"/n,au["receipts"][n])["arms"]["original70"]
            qs=[q for q,_,_ in group]
            sources[n]=(panel,qs,raw["rows"],raw["seconds"],au["receipts"][n])
    archive=read(folder/"development/VERIFIED.json")
    for n,h in archive["receipts"].items():
        i=int(n.split("-")[0]);r=checked_batch(folder/"development"/n,h)["arms"]["original"]
        sources["SciQ-"+n]=("SciQ",scope[i*8:i*8+8],r["rows"],r["wall"],h)
    return sources


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root);out=folder/"resume16-live";out.mkdir(exist_ok=True)
    source=read(folder/"resume16/AUDIT.json");assert source["eligible"]
    groups=panels(root,folder)
    reg=register(out/"REGISTRATION.json",dict(source=hash_file(folder/"resume16/AUDIT.json"),runner=hash_file(Path(__file__)),
        capture=hash_file(Path(capture.__code__.co_filename)),controls={n:v[-1] for n,v in groups.items()},q=q.sha256,limit=LIMIT,
        rule="Transfer the single frozen 16-token continuation to all 26 SciQ word-form, 23 ARC-Challenge and 7 ARC-Easy exposed development questions. Pay full repeated prefix on a forced stop, make one terminal readout. Historical matched Original70 controls, different timing windows. Evaluation labels withheld from inference."))
    b=None;hashes={};paired={};wall={}
    for n,(panel,qs,ctrl,sec,_) in groups.items():
        path=out/n;s=int(Path(n).stem.split("-")[-1])
        if not path.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in qs]
            t=perf_counter();rows=run_batch(b,v60.short,ps,model)
            atomic(path,dict(registration=reg,rows=rows,seconds=perf_counter()-t))
        d=read(path);assert d["registration"]==reg;hashes[n]=hash_file(path)
        times=wall.setdefault((panel,s),[0.,0.]);times[0]+=sec;times[1]+=d["seconds"]
        for q,e,c in zip(qs,d["rows"],ctrl,strict=True):
            k=q["id"];assert k==e["id"]==c["problem_id"] and e["seed"]==s
            hit=lambda t:int(grade_answer(t,q["answer"],q["grader"]).correct)
            old=hit((c["raw"].get("answer") or {}).get("text",""));new=hit(e["text"])
            g=len(e["initial"]["reasoning"])+int(e["forced"])+len(e["suffix"])+e["readout"]["generated"]+2
            sub=len(e["initial"]["prompt"])+e["resubmitted"]+e["readout"]["submitted"]+sum(v["submitted"] for v in e["entry"])
            assert len(e["suffix"])<LIMIT and (e["gen"],e["total"])==(g,g+sub)
            assert e["resubmitted"]==(len(e["initial"]["prompt"])+len(e["initial"]["reasoning"]))*int(e["forced"])
            bucket=paired.setdefault(panel,{}).setdefault(s,{})
            assert k not in bucket
            bucket[k]=[old,new,c["output_tokens"],g,c["output_tokens"]+c["input_tokens_submitted"],g+sub]
        print(n,flush=True)
    report={}
    for panel,states in paired.items():
        for s,data in states.items():
            v=np.array(list(data.values()));n=len(v)
            assert n=={"ARC-Challenge":23,"SciQ":26,"ARC-Easy":7}[panel]
            sums=v.sum(axis=0)
            sample=v[np.random.default_rng(103313).integers(0,n,(20000,n))].sum(axis=1).T
            intervals=[np.quantile(x,[.025,.975]).tolist() for x in (100*(sample[1]-sample[0])/n,100*(1-sample[3]/sample[2]),100*(1-sample[5]/sample[4]))]
            metrics=[source["source"][form][str(s)] for form in ("digit","word")]
            mean=np.array([sum(m[k] for m in metrics)/sum(m["n"] for m in metrics) for k in ("gen","total")])
            wape=100*np.abs(v[:,[3,5]]-mean).sum(axis=0)/sums[[3,5]]
            report.setdefault(panel,{})[s]=dict(n=n,correct=sums[:2].tolist(),gen=sums[2:4].tolist(),total=sums[4:6].tolist(),seconds=wall[panel,s],
                delta_pp=100*(sums[1]-sums[0])/n,saving_pct=100*(1-sums[3]/sums[2]),total_saving_pct=100*(1-sums[5]/sums[4]),
                cost_wape_pct=wape.tolist(),paired95=intervals,passes=bool(sums[1]>sums[0] and 2*sums[3]<=sums[2]))
    atomic(out/"AUDIT.json",dict(independent=False,registration=reg,receipts=hashes,paired=paired,by_panel=report,
        scope="Per arm order Original70 then candidate. Paired intervals for accuracy difference, generated saving, total saving. Training-only candidate cost WAPE for generated then total. Complete candidate wall and earlier matched Original70 wall."))
    for panel,results in report.items(): print(panel,results,flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
