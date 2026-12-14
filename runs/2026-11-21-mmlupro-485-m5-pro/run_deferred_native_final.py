"""Delay final scoring until after bounded continuation of a forced stop, on exposed SciQ dev."""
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


def capture(b,ps,threshold):
    prompts=[b.prepare(p.question) for p,_ in ps]
    traces=[[] for _ in ps]
    sampler=b.generate_many.__globals__["sampler"]
    sampling=[gate_sampler(sampler(derived_seed(s,p.id,"checkpoint"),b.sampling),b.think_end,threshold,trace)
              for (p,s),trace in zip(ps,traces,strict=True)]
    g=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=min(8,len(ps)))
    try:
        ids=g.insert(prompts,max_tokens=[INITIAL_CAP]*len(ps),samplers=sampling,
            stop_sequences=[StopSequences([[t] for t in list(b.eos_ids)+[b.think_end]]) for _ in ps])
        tokens={i:[] for i in ids};done=set()
        while len(done)<len(ps):
            replies=g.next_generated()
            if not replies:raise RuntimeError("Missing early prefix")
            for reply in replies:
                tokens[reply.uid].append(reply.token)
                if reply.finish_reason:done.add(reply.uid)
        mx.synchronize(g.stream)
    finally:g.close()
    rows=[]
    for uid,prompt,trace,(p,s) in zip(ids,prompts,traces,ps,strict=True):
        t=tokens[uid];ordinary=int(trace[len(t)-1][0].item());forced=t[-1]!=ordinary
        if forced:assert t[-1]==b.think_end and ordinary not in b.eos_ids
        reason="think_end" if t[-1]==b.think_end else "eos" if t[-1] in b.eos_ids else "length"
        st=State(p.id,p.question,tuple(prompt),tuple(t),b.tokenizer.decode(t,skip_special_tokens=True),reason,4608,s,0.)
        rows.append((st,forced,ordinary))
    return rows


def run_batch(b,short,ps,model):
    states=capture(b,ps,model["native_threshold"])
    ix=[i for i,(_,forced,_) in enumerate(states) if forced]
    requests=[]
    for i in ix:
        st,_,ordinary=states[i];p,s=ps[i]
        prefix=list(st.prompt+st.reasoning[:-1]) + [ordinary]
        requests.append((prefix,CAP-1,derived_seed(s,p.id,"resume-native-64"),True))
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


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root);out=folder/"deferred-final";out.mkdir(exist_ok=True)
    old=read(folder/"development/VERIFIED.json");training=read(folder/"resume64/VALUE.json")
    assert all(sum(group[str(seed)]["after"]-group[str(seed)]["early"] for group in training["physical"].values())>0 for seed in (103303,103307))
    reg=register(out/"REGISTRATION.json",dict(source=hash_file(folder/"resume64/VALUE.json"),existing_development=hash_file(folder/"development/VERIFIED.json"),
        runner=hash_file(Path(__file__)),q=q.sha256,cap=CAP,scope="Exploratory follow-up on the same exposed 26 development questions. On every forced early stop, pay for restoration and at most 63 more sampled tokens, reusing the captured trace; make exactly one final numeric read and two entry reads. Preserve both submitted prompt costs. Paired old Original70 times are in a different session. No evaluation on the formal reserve."))
    qs=roster(folder,"development");b=None;hashes={};paired={};times={}
    for start in range(0,len(qs),8):
        group=qs[start:start+8]
        for s in (103303,103307):
            name=f"{start//8:03}-{s}.json";path=out/name
            if not path.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in group]
                begin=perf_counter();rows=run_batch(b,v60.short,ps,model)
                atomic(path,dict(registration=reg,rows=rows,seconds=perf_counter()-begin))
            raw=read(path);assert raw["registration"]==reg
            control=checked_batch(folder/"development"/name,old["receipts"][name])
            hashes[name]=hash_file(path);times[s]=times.get(s,0.)+raw["seconds"]
            for v,e,c in zip(group,raw["rows"],control["arms"]["candidate"]["rows"],strict=True):
                k=v["id"];n=c["native"]
                assert e["id"]==c["id"]==k and e["seed"]==s
                assert e["initial"]["reasoning"]==n["state"]["reasoning"] and e["ordinary"]==n["ordinary_token"] and e["forced"]==n["forced"]
                assert e["gen"]==len(n["state"]["reasoning"])+int(e["forced"])+len(e["suffix"])+e["readout"]["generated"]+2
                assert e["submitted"]==len(n["state"]["prompt"])+e["resubmitted"]+e["readout"]["submitted"]+sum(d["submitted"] for d in e["entry"])
                hit=int(grade_answer(e["text"],v["answer"],v["grader"]).correct)
                paired.setdefault(s,{})[k]=dict(correct=hit,gen=e["gen"],total=e["total"],forced=e["forced"])
            print(name,flush=True)
    result={}
    for s,records in paired.items():
        oldseed=old["by_seed"][str(s)];a=oldseed["arms"]["original"];early=oldseed["arms"]["candidate"]
        sums={k:sum(v[k] for v in records.values()) for k in ("correct","gen","total","forced")}
        keys=list(records);n=len(keys)
        assert n==26
        paired_ci={}
        ii=np.random.default_rng(103313).integers(0,n,(20000,n))
        for k in ("correct","gen","total"):
            x=np.array([records[i][k] for i in keys])[ii].sum(axis=1)
            y=np.array([old["details"][str(s)]["original"][i][k] for i in keys])[ii].sum(axis=1)
            metric=100*(x-y)/n if k=="correct" else 100*(1-x/y)
            paired_ci[k]=np.quantile(metric,[.025,.975]).tolist()
        result[s]=dict(n=n,**sums,seconds=times[s],original=a,early=early,gen_saving_pct=100*(1-sums["gen"]/a["gen"]),
            total_saving_pct=100*(1-sums["total"]/a["total"]),delta_pp=100*(sums["correct"]-a["correct"])/n,
            paired95=paired_ci,passes_dev=sums["correct"]>a["correct"] and 2*sums["gen"]<=a["gen"])
    atomic(out/"AUDIT.json",dict(independent=False,registration=reg,receipts=hashes,by_seed=result,paired=paired))
    print(result)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
