"""Keep native sampler and cache when the batch allocates Original70 to a question."""
from collections import Counter,defaultdict
from pathlib import Path
import fcntl
import sys
from time import perf_counter
import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_stream_review import features,predict,review_cost
from measure_stream_review import FIRST,LAST,ROOT,STUDY,observation
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from price_stream_reuse import price
from run_resume16_transfer import panels
from run_stream_review import counted_sampler
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.state import State,eligible


def policy(b,q,pairs,model,fraction):
    from stochastic_voc import verify_tail_online as original
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    start=perf_counter()
    prompts=[b.prepare(p.question) for p,_ in pairs]
    rows=[dict(tokens=[],early=None,late=None,finish=None,action=None,prompt=len(pr)) for pr in prompts]
    sampler=b.generate_many.__globals__["sampler"];calls=Counter()
    samplers=[counted_sampler(sampler(derived_seed(s,p.id,"checkpoint"),b.sampling),calls,i) for i,(p,s) in enumerate(pairs)]
    g=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=len(pairs))
    allocated=False
    try:
        ids=g.insert(prompts,max_tokens=[256]*len(pairs),samplers=samplers,
                stop_sequences=[StopSequences([[t] for t in b.eos_ids+[b.think_end]]) for _ in pairs])
        pos={u:i for i,u in enumerate(ids)};active=set(ids)
        while active:
            replies=g.next_generated();assert replies
            remove=[]
            for v in replies:
                i=pos[v.uid];p,_=pairs[i];r=rows[i];r["tokens"].append(v.token)
                if v.finish_reason:
                    r["finish"]="think_end" if v.token==b.think_end else "eos" if v.token in b.eos_ids else "length"
                    active.remove(v.uid)
                if not allocated:
                    assert len(r["tokens"])<=FIRST
                    if len(r["tokens"])==FIRST or v.finish_reason:r["early"]=observation(b,p.question,r["tokens"])
                elif r["action"]==1 and (len(r["tokens"])==LAST or v.finish_reason):
                    r["late"]=observation(b,p.question,r["tokens"])
                    if not v.finish_reason:remove.append(v.uid)
            if not allocated and all(r["early"] is not None for r in rows):
                terminal=[r["finish"] is not None for r in rows]
                x=[features(p.question,r["prompt"],r["early"],t) for (p,_),r,t in zip(pairs,rows,terminal,strict=True)]
                a,forecasts,budget=price(predict(model,x),[r["early"] for r in rows],[r["prompt"] for r in rows],terminal,fraction)
                for uid,r,act,forecast in zip(ids,rows,a,forecasts,strict=True):
                    r["action"]=int(act);r["forecast"]=forecast.tolist()
                    if act==0 and uid in active:remove.append(uid)
                allocated=True
            if remove:
                g.remove(remove);active.difference_update(remove)
        mx.synchronize(g.stream)
    finally:g.close()
    assert allocated
    specs={}
    for i,(r,(p,s)) in enumerate(zip(rows,pairs,strict=True)):
        if r["action"]!=2:continue
        assert r["finish"] in ("think_end","length")
        state=State(p.id,p.question,tuple(prompts[i]),tuple(r["tokens"]),b.tokenizer.decode(r["tokens"],skip_special_tokens=True),r["finish"],4608,s,perf_counter()-start)
        action=q.predict(state,eligible(state,512,4096))[0]
        specs[i]=state,action,derived_seed(s,state.id,original.JOB+"-original"),p
    meter=RequestLedger(b);late=original.original_actions(meter,specs)
    assert meter.generated==sum(v["cost"]["generated_tokens"] for v in late.values())
    assert meter.submitted==sum(v["cost"]["input_tokens_submitted"] for v in late.values())
    for i,(r,(p,s)) in enumerate(zip(rows,pairs,strict=True)):
        a=r["action"];r["sampled"]=calls[i];r["lookahead"]=calls[i]-len(r["tokens"])
        assert r["lookahead"] in (0,1)
        g,t=(calls[i]+np.array([0,r["prompt"]])+review_cost(r["early"]))
        if a==2:
            ans=late[i];r["tail"]=ans;r["native_state_id"]=specs[i][0].id
            g+=ans["cost"]["generated_tokens"];t+=ans["cost"]["generated_tokens"]+ans["cost"]["input_tokens_submitted"]
            text=(ans.get("answer") or {}).get("text","")
        else:
            end=r["early"]
            if a==1:
                end=r["late"];v=review_cost(end);g+=v[0];t+=v[1]
            text=r"\boxed{"+options(p.question)[end["choice"]]+"}"
            g+=end["emit"];t+=end["emit"]
        r.update(id=p.id,seed=s,text=text,gen=int(g),total=int(t))
    return rows,budget


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root);study=root/ROOT/STUDY;out=study/"reuse-live";out.mkdir(exist_ok=True)
    freeze=read(study/"REUSE_FROZEN.json");model=checked_batch(study/"FROZEN.json",freeze["source"])["model"]
    refs=panels(root,word);control=read(study/"live/VERIFIED.json")
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),frozen=hash_file(study/"REUSE_FROZEN.json"),
           controls=hash_file(study/"live/VERIFIED.json"),scope="Previously timed and rescored Original70 from same host and original question batches. New candidate timed separately. Native KV stream persists across paid reviews; no original prompt resubmission to get the 256-token checkpoint. All requests made by the Original70 action itself metered. Normal sampler lookahead recorded per question."))
    b=None;receipts={};by_panel=defaultdict(lambda:defaultdict(list));elapsed=defaultdict(lambda:np.zeros(2))
    for name,(panel,qs,_,_,_) in refs.items():
        s=int(Path(name).stem.split("-")[-1]);f=out/name
        base=checked_batch(study/"live"/name,control["receipts"][name])["arms"]["control"]
        if not f.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            pairs=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in qs]
            started=perf_counter();rows,budget=policy(b,q,pairs,model,freeze["fraction"])
            atomic(f,dict(registration=reg,wall=perf_counter()-started,rows=rows,budget=budget))
        d=read(f);assert d["registration"]==reg;receipts[name]=hash_file(f)
        elapsed[panel,s]+=[base["wall"],d["wall"]]
        for v,c,r in zip(qs,base["rows"],d["rows"],strict=True):
            assert c["problem_id"]==r["id"]==v["id"]
            hit=lambda t:int(grade_answer(t,v["answer"],v["grader"]).correct)
            old=hit((c["raw"].get("answer") or {}).get("text",""))
            match=None if r["action"]!=2 else (r["tokens"]==c["original_state"]["reasoning"])
            by_panel[panel][str(s)].append(dict(id=v["id"],a=r["action"],old=old,hit=hit(r["text"]),og=c["output_tokens"],
                ot=c["output_tokens"]+c["input_tokens_submitted"],g=r["gen"],t=r["total"],forecast=r["forecast"],
                reused_native_matches=match))
        print(name,flush=True)
    result={}
    for p,ss in by_panel.items():
        result[p]={}
        for s,rows in ss.items():
            mat=np.array([[r[k] for k in ("old","hit","og","g","ot","t")] for r in rows]);n=len(rows)
            assert n=={"ARC-Challenge":23,"SciQ":26,"ARC-Easy":7}[p] and len({r["id"] for r in rows})==n
            o,a,og,g,ot,t=mat.sum(axis=0);boot=mat[np.random.default_rng(103313).integers(n,size=(20000,n))].sum(axis=1)
            result[p][s]=dict(n=n,control=[int(o),int(og),int(ot)],candidate=[int(a),int(g),int(t)],delta_pp=100*(a-o)/n,
                savings=[100*(1-g/og),100*(1-t/ot)],actions=dict(Counter(r["a"] for r in rows)),
                seconds_control_candidate=elapsed[p,int(s)].tolist(),wape=(100*abs(mat[:,[3,5]]-[r["forecast"] for r in rows]).sum(axis=0)/[g,t]).tolist(),
                paired95=[np.quantile(x,[.025,.975]).tolist() for x in (100*(boot[:,1]-boot[:,0])/n,100*(1-boot[:,3]/boot[:,2]),100*(1-boot[:,5]/boot[:,4]))],
                original_prefix_matches=sum(r["reused_native_matches"] is True for r in rows))
    atomic(out/"VERIFIED.json",dict(independent=False,registration=reg,receipts=receipts,by_panel=result,rows=by_panel))
    for k,ss in result.items():print(k,[r["candidate"] for r in ss.values()])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
