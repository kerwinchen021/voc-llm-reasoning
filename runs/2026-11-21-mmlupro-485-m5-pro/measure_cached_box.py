"""Check a short native finalization from the real decoder cache against full re-prefill."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl
import sys

import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_stream_review import FIRST,ROOT,STUDY
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_stream_review import counted_sampler
from stage_range_training import lines
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation,derived_seed

CAP=24


def native(b,qs,seed):
    prompts=[b.prepare(q["question"]) for q in qs];calls=Counter()
    sampler=b.generate_many.__globals__["sampler"]
    g=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=len(qs))
    try:
        uids=g.insert(prompts,max_tokens=[FIRST]*len(qs),samplers=[counted_sampler(sampler(derived_seed(seed,q["id"],"checkpoint"),b.sampling),calls,q["id"]) for q in qs],
                 stop_sequences=[StopSequences([[i] for i in b.eos_ids+[b.think_end]]) for _ in qs])
        pos={u:i for i,u in enumerate(uids)};pieces=[[] for _ in qs];caches={};suffix={}
        while len(caches)<len(qs):
            replies=g.next_generated();assert replies
            for v in replies:
                i=pos[v.uid];pieces[i].append(v.token)
                if v.finish_reason is None:continue
                tokens=prompts[i]+pieces[i]
                assert list(v.all_tokens)==tokens and all(z.offset==len(tokens) for z in v.prompt_cache)
                caches[i]=v.prompt_cache
                reason="think_end" if v.token==b.think_end else "eos" if v.token in b.eos_ids else "length"
                suffix[i]=b.finalization_suffix(Generation(pieces[i],"",reason,0.))+b.encode("Final answer: "+r"\boxed{")
        mx.synchronize(g.stream)
    finally:g.close()
    return prompts,pieces,[caches[i] for i in range(len(qs))],[suffix[i] for i in range(len(qs))],[calls[q["id"]] for q in qs]


def answers(b,seqs,caches=None):
    g=BatchGenerator(b.model,completion_batch_size=16,prefill_batch_size=len(seqs));calls=Counter();started=perf_counter()
    try:
        uids=g.insert(seqs,max_tokens=[CAP]*len(seqs),caches=caches,
              samplers=[counted_sampler(lambda logits:mx.argmax(logits,axis=-1),calls,i) for i in range(len(seqs))],
              stop_sequences=[StopSequences([[t] for t in b.eos_ids]) for _ in seqs])
        pos={u:i for i,u in enumerate(uids)};tokens=[[] for _ in seqs];done=set()
        while len(done)<len(seqs):
            replies=g.next_generated();assert replies
            remove=[]
            for v in replies:
                i=pos[v.uid];tokens[i].append(v.token)
                if v.finish_reason:done.add(i)
                elif "}" in b.tokenizer.decode(tokens[i],skip_special_tokens=True):
                    done.add(i);remove.append(v.uid)
            if remove:g.remove(remove)
        mx.synchronize(g.stream)
    finally:g.close()
    return [dict(ids=t,body=b.tokenizer.decode(t,skip_special_tokens=True),sampled=calls[i]) for i,t in enumerate(tokens)],perf_counter()-started


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root);src=word.parent
    out=root/ROOT/STUDY/"cached-box";out.mkdir(exist_ok=True)
    refs={n:h for n,h in read(src/"paired/AUDIT.json")["receipts"].items() if n.startswith("pilot/")}
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=refs,native_cap=FIRST,answer_cap=CAP,
       scope="Author training pilot only. Fork the actual per-sequence cache returned at prefix end, then greedily generate until first closing brace or cap. Also recompute the identical full prompt for a tokenwise cache control with counterbalanced execution order. Count sampler lookahead, failed proposals, all actual submissions and logical prefix length separately. No prospective cost assigned to the audit-only control. Invalid proposals price a complete Original70 restart from its matched training receipt."))
    bank={v["id"]:v for v in lines(src/"train.jsonl")};backend=None;receipts={};results={}
    for name,h in refs.items():
        seed=int(Path(name).stem.split("-")[-1]);base=checked_batch(src/name,h)["arms"]["original"]["rows"];qs=[bank[r["problem_id"]] for r in base];f=out/Path(name).name
        if not f.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter();ps,ids,caches,suffixes,ncalls=native(backend,qs,seed);wall=perf_counter()-start
            all_ids=[p+t+s for p,t,s in zip(ps,ids,suffixes,strict=True)]
            order=["cached","refill"] if seed==103303 else ["refill","cached"]
            runs={}
            for arm in order:
                out_rows,sec=answers(backend,suffixes,caches) if arm=="cached" else answers(backend,all_ids)
                runs[arm]=dict(rows=out_rows,wall=sec)
            atomic(f,dict(registration=reg,control=h,order=order,arms=runs,native_seconds=wall,
                          prefix=ids,submitted=list(map(len,ps)),append=list(map(len,suffixes)),native_draws=ncalls))
        d=read(f);assert d["registration"]==reg and d["control"]==h;receipts[f.name]=hash_file(f);stat=Counter()
        for i,(v,c) in enumerate(zip(qs,base,strict=True)):
            z=d["arms"]["cached"]["rows"][i];ref=d["arms"]["refill"]["rows"][i]
            accepted=proposal(r"\boxed{"+z["body"].split("}",1)[0]+"}",options(v["question"])) if "}" in z["body"] else None
            old=int(grade_answer((c["raw"].get("answer") or {}).get("text",""),v["answer"],v["grader"]).correct)
            hit=int(grade_answer(r"\boxed{"+accepted+"}",v["answer"],v["grader"]).correct) if accepted is not None else old
            g=d["native_draws"][i]+z["sampled"];sub=d["submitted"][i]+d["append"][i]
            if accepted is None:g+=c["output_tokens"];sub+=c["input_tokens_submitted"]
            skipped=d["submitted"][i]+len(d["prefix"][i])
            stat.update(n=1,valid=int(accepted is not None),accepted_correct=hit if accepted is not None else 0,
                correct=hit,original=old,gen=g,total=g+sub,logical_total=g+sub+skipped,skip_prefill=skipped,
                original_gen=c["output_tokens"],original_total=c["output_tokens"]+c["input_tokens_submitted"],
                same_tokens=int(z["ids"]==ref["ids"]),same_native=int(d["prefix"][i]==c["original_state"]["reasoning"][:FIRST]))
        results[str(seed)]=dict(stat,native_seconds=d["native_seconds"],cached_read_seconds=d["arms"]["cached"]["wall"],full_read_seconds=d["arms"]["refill"]["wall"])
    atomic(out/"AUDIT.json",dict(independent=False,registration=reg,receipts=receipts,by_seed=results))
    print(results)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
