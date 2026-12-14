"""Four paired continuation draws on identical 64-token source states, at two nested depths."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import fcntl
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_stream_review import review_cost
from measure_stream_review import FIRST,ROOT,STUDY,SEEDS,batches,observation
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed

DEPTHS=(32,128)


def inputs(root):
    study=root/ROOT/STUDY;src=study/"source";audit=read(src/"RECEIPTS.json");rows=[]
    for n,(panel,qs,base,_,_) in batches(root,"source"):
        saved=checked_batch(src/n,audit["batches"][n])["rows"]
        for q,c in zip(qs,base,strict=True):
            k=q["id"];r=saved[k]
            rows.append(dict(v=q,c=c,e=r["early"],old_late=r["late"],seed=c["seed"],panel=panel))
    science=sorted({r["v"]["id"] for r in rows if r["panel"]=="SciQ-pilot"})
    mmlu=sorted({r["v"]["id"] for r in rows if r["panel"]=="MMLU"},
                key=lambda k:sha256(("stream-gain-pilot/"+k).encode()).digest())[:8]
    ids=mmlu+science;assert len(set(ids))==16
    return ids,{(r["v"]["id"],r["seed"]):r for r in rows if r["v"]["id"] in ids}


def costed(r,z,depth):
    ids=r["c"]["original_state"];e=r["e"];q=r["v"]
    hit=lambda obs:int(grade_answer(r"\boxed{"+options(q["question"])[obs["choice"]]+"}",q["answer"],q["grader"]).correct)
    kept=e["kept"]
    sunk=kept+1+np.array([0,len(ids["prompt"])])+review_cost(e)
    if depth==0 or z["natural"]:
        return np.r_[hit(e),sunk+e["emit"]]
    ob=z[str(depth)]
    used=min(len(z["suffix"]),depth);suf=review_cost(ob)+ob["emit"]
    # Original probe already charged its lookahead. Resume uses a separately derived
    # stream, re-submits the entire observed context, and has its own lookahead.
    extra=used+1+np.array([0,len(ids["prompt"])+kept])+suf
    return np.r_[hit(ob),sunk+extra]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,_=bind(root);study=root/ROOT/STUDY;out=study/"gain-replicates";out.mkdir(exist_ok=True)
    ids,bank=inputs(root);reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=hash_file(study/"source/RECEIPTS.json"),
        ids=ids,seeds=list(SEEDS),draws=4,depths=list(DEPTHS),q=qmodel.sha256,
        scope="16 training questions only, 8 prior science pilot and 8 label-blind hash-selected MMLU source questions. Freeze the actual 64-token state in each seed, resubmit it, sample a new 128-token suffix on four independent substreams, physically read at +32 and +128 along the same suffix. Common state and draw for every action comparison. Stop at natural termination. First two reviews are sunk, mid-review excluded for +128; resumed branch pays full context and conservative sampler lookahead. Cross-draw selection is a repeatability diagnostic, not a deployable or independent accuracy score."))
    backend=None;receipts={};matrix={};groups={}
    for seed in SEEDS:
        for offset in (0,8):
            batch=[bank[k,seed] for k in ids[offset:offset+8]]
            for j in range(4):
                name=f"{offset//8:03}-{seed}-{j}.json";f=out/name
                if not f.exists():
                    if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                    start=perf_counter();req=[];active=[]
                    for r in batch:
                        v=r["v"];st=r["c"]["original_state"];first=st["reasoning"][:FIRST]
                        if len(first)<FIRST or (len(st["reasoning"])==FIRST and st["finish_reason"]!="length"):continue
                        req.append((st["prompt"]+first,128,derived_seed(seed,v["id"],"stream-gain-draw-"+str(j)),True));active.append(v["id"])
                    draws=dict(zip(active,backend.generate_many(req) if req else [],strict=True));outrows={}
                    for r in batch:
                        v=r["v"];k=v["id"];first=r["c"]["original_state"]["reasoning"][:FIRST]
                        if k not in draws:outrows[k]=dict(natural=True);continue
                        gen=draws[k];tail=list(gen.token_ids);assert 0<len(tail)<=128
                        a=observation(backend,v["question"],first+tail[:32])
                        b=observation(backend,v["question"],first+tail) if len(tail)>32 else a
                        outrows[k]={"32":a,"128":b,"suffix":tail,"finish":gen.finish_reason,"natural":False}
                    atomic(f,dict(registration=reg,rows=outrows,collection_seconds=perf_counter()-start))
                d=read(f);assert d["registration"]==reg;receipts[name]=hash_file(f)
                for r in batch:
                    k=r["v"]["id"];piece=d["rows"][k]
                    matrix.setdefault(k,{}).setdefault(str(seed),[]).append([costed(r,piece,h).tolist() for h in (0,*DEPTHS)])
                    groups[k]=r["panel"]
                print(name,flush=True)
    assert all(len(m)==4 for ss in matrix.values() for m in ss.values())
    result={};paired={}
    for k,ss in matrix.items():
        paired[k]={}
        for s,a in ss.items():
            m=np.array(a);utils=m[:,:,0]-.1*m[:,:,1]/1024.
            pairs={}
            for lo,hi in ((0,1),(0,2),(1,2)):
                delta=utils[:,hi]-utils[:,lo];hits=m[:,hi,0]-m[:,lo,0]
                pairs[f"{lo}-{hi}"]=dict(mean=float(delta.mean()),paired_se=float(delta.std(ddof=1)/2),hit_deltas=hits.tolist())
            paired[k][s]=pairs
    for p in sorted(set(groups.values())):
        result[p]={}
        for seed in SEEDS:
            keys=[k for k in ids if groups[k]==p];ms=np.array([matrix[k][str(seed)] for k in keys])
            util=ms[:,:,:,0]-.1*ms[:,:,:,1]/1024.
            held=np.zeros(3);one=np.zeros(3);decisions=[];matches=0
            for j in range(4):
                other=[i for i in range(4) if i!=j];sel=util[:,other,:].mean(axis=1).argmax(axis=1)
                alt=util[:,(j+1)%4,:].argmax(axis=1)
                held+=ms[np.arange(len(keys)),j,sel].sum(axis=0)/4
                one+=ms[np.arange(len(keys)),j,alt].sum(axis=0)/4
                decisions.append(sel);matches+=int((sel==alt).sum())
            result[p][str(seed)]=dict(n=len(keys),fixed=ms.mean(axis=1).sum(axis=0).tolist(),
                three_other_draws=held.tolist(),single_other_draw=one.tolist(),agreed_choices=matches,
                all_four_leave_one_out_choices_same=int((np.ptp(decisions,axis=0)==0).sum()),
                matched_controls=np.sum([[int(grade_answer((r["c"]["raw"].get("answer") or {}).get("text",""),r["v"]["answer"],r["v"]["grader"]).correct),r["c"]["output_tokens"],r["c"]["output_tokens"]+r["c"]["input_tokens_submitted"]]
                    for r in (bank[k,seed] for k in keys)],axis=0).astype(int).tolist())
    atomic(out/"AUDIT.json",dict(independent=False,registration=reg,receipts=receipts,actions=["stop","plus32","plus128"],by_panel=result,
           matrix=matrix,paired_utility=paired))
    print(result)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
