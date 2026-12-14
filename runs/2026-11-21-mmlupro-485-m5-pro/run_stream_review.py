"""Time a frozen stopping policy and Original70 in counterbalanced paired science batches."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys
from time import perf_counter
import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_stream_review import choose,features,predict,review_cost
from measure_stream_review import FIRST,LAST,ROOT,SEEDS,STUDY,observation
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed


def counted_sampler(base,counter,k):
    def sample(logits):
        counter[k]+=1
        return base(logits)
    return sample


def run_policy(b,q,v60,pairs,frozen):
    prompts=[b.prepare(p.question) for p,_ in pairs]
    calls=Counter();sampler=b.generate_many.__globals__["sampler"]
    samplers=[counted_sampler(sampler(derived_seed(s,p.id,"checkpoint"),b.sampling),calls,p.id) for p,s in pairs]
    g=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=min(8,len(pairs)))
    rows={};restarts=[]
    try:
        ids=g.insert(prompts,max_tokens=[LAST]*len(pairs),samplers=samplers,
            stop_sequences=[StopSequences([[i] for i in b.eos_ids+[b.think_end]]) for _ in pairs])
        positions={uid:i for i,uid in enumerate(ids)}
        for (p,_),prompt in zip(pairs,prompts,strict=True):
            rows[p.id]=dict(tokens=[],prompt=len(prompt),early=None,late=None,action=None)
        pending=set(ids)
        while pending:
            responses=g.next_generated();assert responses
            remove=[]
            for response in responses:
                uid=response.uid;i=positions[uid];p,s=pairs[i];r=rows[p.id];r["tokens"].append(int(response.token))
                terminal=response.finish_reason is not None
                if r["early"] is None and (len(r["tokens"])==FIRST or terminal):
                    e=observation(b,p.question,r["tokens"]);r["early"]=e
                    x=features(p.question,r["prompt"],e,terminal)
                    scores=predict(frozen["model"],[x])
                    r["value"]=scores[0].tolist()
                    a=int(choose(scores,frozen["price"],[terminal])[0]);r["action"]=a
                    if a!=1:
                        if not terminal:remove.append(uid)
                        pending.remove(uid)
                        if a==2:restarts.append((p,s))
                        continue
                if terminal:
                    assert r["action"]==1 and len(r["tokens"])>FIRST
                    r["late"]=observation(b,p.question,r["tokens"]);pending.remove(uid)
            if remove:g.remove(remove)
        mx.synchronize(g.stream)
    finally:g.close()
    restarted={r["problem_id"]:r for r in baseline(b,q,v60,restarts)["rows"]} if restarts else {}
    for p,s in pairs:
        r=rows[p.id];a=r["action"];e=r["early"];late=r["late"]
        r["sampled"]=calls[p.id];r["lookahead"]=calls[p.id]-len(r["tokens"])
        assert r["lookahead"] in (0,1)
        bill=calls[p.id]+np.array([0,r["prompt"]])+review_cost(e)
        if late is not None:bill+=review_cost(late)
        if a==2:
            v=restarted[p.id];r["original_retry"]=v
            r["text"]=(v["raw"].get("answer") or {}).get("text","")
            bill+=[v["output_tokens"],v["output_tokens"]+v["input_tokens_submitted"]]
        else:
            used=e if late is None else late
            r["text"]=r"\boxed{"+options(p.question)[used["choice"]]+"}"
            bill+=used["emit"]
        r["gen"],r["total"]=map(int,bill)
        estimated_early=FIRST if e["kept"]==FIRST else e["kept"]
        expected=estimated_early+1+np.array([0,r["prompt"]])+review_cost(e)+e["emit"]
        r["forecast"]=(expected+1024*np.array(r["value"])[a,1:]).tolist()
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root);study=root/ROOT/STUDY;out=study/"live";out.mkdir(exist_ok=True)
    frozen=read(study/"FROZEN.json");refs=panels(root,word)
    assert set(frozen["train_ids"]).isdisjoint(v["id"] for group in refs.values() for v in group[1])
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),frozen=hash_file(study/"FROZEN.json"),
       observation=hash_file(Path(observation.__code__.co_filename)),decision=hash_file(Path(choose.__code__.co_filename)),
       controls={n:v[-1] for n,v in refs.items()},scope="Rerun candidate and Original70 on the same initialized local backend with order reversed across seeds and batches. Real KV state retained on continue; every native sampler call charged, including discarded lookahead. Sunk probes and complete retries paid. Baseline uses standard Original70 emitted-token ledger. Exposed development only."))
    backend=None;receipts={};reports=defaultdict(lambda:defaultdict(list));times=defaultdict(lambda:np.zeros(2))
    for n,(panel,qs,historical,_,h) in refs.items():
        s=int(Path(n).stem.split("-")[-1]);index=int(Path(n).stem.split("-")[-2])
        order=["q","control"] if (index+SEEDS.index(s))%2==0 else ["control","q"]
        f=out/n
        if not f.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            pairs=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in qs];arms={}
            for a in order:
                start=perf_counter()
                batch=run_policy(backend,q,v60,pairs,frozen) if a=="q" else baseline(backend,q,v60,pairs)["rows"]
                arms[a]=dict(rows=batch,wall=perf_counter()-start)
            atomic(f,dict(registration=reg,source=h,order=order,arms=arms))
        d=read(f);assert d["registration"]==reg and d["order"]==order and d["source"]==h
        receipts[n]=hash_file(f);arms=d["arms"];times[panel,s]+=[arms["control"]["wall"],arms["q"]["wall"]]
        for v,c,prev in zip(qs,arms["control"]["rows"],historical,strict=True):
            k=v["id"];assert k==c["problem_id"]==prev["problem_id"];r=arms["q"]["rows"][k]
            hit=lambda t:int(grade_answer(t,v["answer"],v["grader"]).correct)
            old=hit((c["raw"].get("answer") or {}).get("text",""))
            same=(old==hit((prev["raw"].get("answer") or {}).get("text","")) and c["output_tokens"]==prev["output_tokens"] and c["input_tokens_submitted"]==prev["input_tokens_submitted"])
            reports[panel][str(s)].append(dict(id=k,original=old,hit=hit(r["text"]),og=c["output_tokens"],ot=c["output_tokens"]+c["input_tokens_submitted"],
                g=r["gen"],t=r["total"],forecast=r["forecast"],action=r["action"],lookahead=r["lookahead"],same_historical=same))
        print(n,flush=True)
    result={}
    for panel,ss in reports.items():
        result[panel]={}
        for s,rows in ss.items():
            mat=np.array([[r[k] for k in ("original","hit","og","g","ot","t")] for r in rows])
            n=len(mat);assert n=={"ARC-Challenge":23,"SciQ":26,"ARC-Easy":7}[panel] and len({r["id"] for r in rows})==n
            o,a,og,g,ot,t=mat.sum(axis=0);z=mat[np.random.default_rng(103313).integers(n,size=(20000,n))].sum(axis=1)
            forecast=np.array([r["forecast"] for r in rows])
            result[panel][s]=dict(n=n,control=[int(o),int(og),int(ot)],candidate=[int(a),int(g),int(t)],delta_pp=100*(a-o)/n,
                savings=[100*(1-g/og),100*(1-t/ot)],seconds_control_candidate=times[panel,int(s)].tolist(),
                paired95=[np.quantile(v,[.025,.975]).tolist() for v in (100*(z[:,1]-z[:,0])/n,100*(1-z[:,3]/z[:,2]),100*(1-z[:,5]/z[:,4]))],
                wape=(100*abs(forecast-mat[:,[3,5]]).sum(axis=0)/[g,t]).tolist(),actions=dict(Counter(r["action"] for r in rows)),
                discarded=sum(r["lookahead"] for r in rows),matched_original=sum(r["same_historical"] for r in rows))
    atomic(out/"VERIFIED.json",dict(independent=False,registration=reg,receipts=receipts,by_panel=result,rows=reports))
    print(result)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
