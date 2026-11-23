"""Measure token confidence on exact archived v60 drafts and validate against live decoding."""

from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_route_confirmation import REG
import portable_voc


TAIL=12
SAMPLE=10
LIVE_GROUPS={"000","001"}


def positions(n):
    whole=[min(n-1,i*n//SAMPLE) for i in range(SAMPLE)]
    tail=range(max(0,n-TAIL),n)
    return sorted(set(whole)|set(tail))


def recorded_cases(backend, short, batch):
    from voc_controller.state import State

    records=[]
    for i,row in enumerate(batch["rows"]):
        answer=row["answer"]
        if answer is None:
            continue
        seed=State.from_dict(row["state"])
        prompt=short.complete_state_input(backend,seed)
        assert answer["token_ids"]
        records.append((i,prompt,answer["token_ids"],positions(len(answer["token_ids"]))))
    return records


def teacher_score(backend,cases):
    import mlx.core as mx

    if not cases:
        return {},0.
    start=perf_counter()
    width=max(len(prompt)+len(answer)-1 for _,prompt,answer,_ in cases)
    assert width<backend.context_limit
    inputs=[]
    labels=[]
    sequence=[]
    index=[]
    for j,(_,prompt,answer,locations) in enumerate(cases):
        prefix=prompt+answer[:-1]
        inputs.append(prefix+[0]*(width-len(prefix)))
        labels.extend(answer[k] for k in locations)
        sequence.extend([j]*len(locations))
        index.extend(len(prompt)-1+k for k in locations)
    model=backend.model
    hidden=model.model(mx.array(inputs))[mx.array(sequence),mx.array(index)]
    head=model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    logits=head(hidden).astype(mx.float32)
    log_z=mx.logsumexp(logits,axis=-1)
    chosen=logits[mx.arange(len(labels)),mx.array(labels)]
    leaders=mx.topk(logits,k=2,axis=-1)
    top=mx.max(leaders,axis=-1)
    bottom=mx.min(leaders,axis=-1)
    # Margin is signed when the archived draw differs from the highest logit.
    relative=chosen-mx.where(chosen==top,bottom,top)
    values=np.asarray(mx.stack([chosen-log_z,relative,top-log_z],axis=-1))
    assert np.isfinite(values).all()
    elapsed=perf_counter()-start
    out={}
    cursor=0
    for i,prompt,answer,loc in cases:
        nums=[any(ch.isdecimal() for ch in backend.tokenizer.decode([answer[k]],skip_special_tokens=True)) for k in loc]
        nxt=cursor+len(loc)
        out[i]=dict(local_positions=loc,statistics=values[cursor:nxt].tolist(),digits=nums,
                    generated=len(answer),submitted=len(prompt)+len(answer)-1,padded=width)
        cursor=nxt
    assert cursor==len(values)
    return out,elapsed


def live_check(backend,short,bank,batch,cases,prepared,phase,cap):
    """Use BatchGenerator's emitted probabilities without changing its sampling."""
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator, StopSequences
    from voc_baseline.inference import derived_seed

    if not cases:
        return {},0.
    start=perf_counter()
    del bank  # Request identities and prompts have already been verified.
    sampling=replace(backend.sampling,temperature=0.)
    # The pinned backend uses argmax for a zero-temperature request.
    seeds=[derived_seed(batch["seed"],batch["ids"][i],phase) for i,_,_,_ in cases]
    assert len(seeds)==len(cases) and sampling.temperature==0
    sampler=lambda logits:mx.argmax(logits,axis=-1)
    generator=BatchGenerator(backend.model,completion_batch_size=16,prefill_batch_size=min(8,len(cases)))
    records={}
    try:
        uids=generator.insert([prompt for _,prompt,_,_ in cases],max_tokens=[cap]*len(cases),
            samplers=[sampler]*len(cases),stop_sequences=[StopSequences([[i] for i in backend.eos_ids]) for _ in cases])
        identity=dict(zip(uids,cases,strict=True))
        kept={uid:[] for uid in uids}
        ids={uid:[] for uid in uids}
        while len(records)<len(cases):
            replies=generator.next_generated()
            if not replies:
                raise RuntimeError("Live replay terminated without all drafts")
            retired=[]
            for reply in replies:
                uid=reply.uid
                i,_,original,loc=identity[uid]
                cursor=len(ids[uid])
                ids[uid].append(reply.token)
                if cursor in loc:
                    score=reply.logprobs.reshape(-1)[reply.token]
                    kept[uid].append((cursor,float(score.item())))
                finish=reply.finish_reason
                if backend.closing_token(reply.token):
                    candidate=backend.tokenizer.decode(ids[uid],skip_special_tokens=True)
                    if short.complete_box(candidate) is not None:
                        if finish is None:
                            retired.append(uid)
                        finish="box"
                if finish:
                    match=ids[uid]==original
                    expected=dict(zip(prepared[i]["local_positions"],prepared[i]["statistics"],strict=True))
                    diffs=[abs(v-expected[k][0]) for k,v in kept[uid]] if match else []
                    records[i]=dict(exact_token_match=match,positions=len(diffs),
                        mean_absolute_logp_delta=float(np.mean(diffs)) if diffs else None,
                        max_absolute_logp_delta=float(max(diffs)) if diffs else None)
            if retired:
                generator.remove(retired)
        mx.synchronize(generator.stream)
    finally:
        generator.close()
    return records,perf_counter()-start


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read

    source=root/"mmlupro-477-full-batch-development"
    output=root/"mmlupro-short-confidence-development"
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest=output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,seal)
        protocol=dict(registration=seal,code=portable_voc.hash_file(Path(__file__)),model=portable_voc.MODEL_SHA,
            q=portable_voc.Q_SHA,source=portable_voc.hash_file(source/"AUDIT.json"),tail=TAIL,stride_samples=SAMPLE,
            live_groups=sorted(LIVE_GROUPS),live_cap=v60.FIRST_CAP)
        status=dict(registration=protocol,status="running",started=utc(),states=0,target=954,scored=0,live_checked=0,errors=0)
        if manifest.exists():
            old=read(manifest)
            assert old["registration"]==protocol
            status["started"]=old["started"]
        atomic(manifest,status)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            files={}
            for name,digest in sorted(read(source/"AUDIT.json")["batch_hashes"].items()):
                path=source/"batches"/name
                assert portable_voc.hash_file(path)==digest
                batch=read(path)
                ids,seed=batch["ids"],batch["seed"]
                save=output/"batches"/name
                if not save.exists():
                    cases=recorded_cases(backend,v60.short,batch)
                    scores,seconds=teacher_score(backend,cases)
                    checked,elapsed=live_check(backend,v60.short,bank,batch,cases,scores,plan["phase"],v60.FIRST_CAP) if name.split("-",1)[0] in LIVE_GROUPS else ({},0.)
                    atomic(save,dict(ids=ids,seed=seed,source=digest,scores={ids[i]:v for i,v in scores.items()},
                         live={ids[i]:v for i,v in checked.items()},teacher_seconds=seconds,live_seconds=elapsed))
                data=read(save)
                assert (data["ids"],data["seed"],data["source"])==(ids,seed,digest)
                assert set(data["scores"])=={qid for qid,row in zip(ids,batch["rows"],strict=True) if row["answer"] is not None}
                files[name]=portable_voc.hash_file(save)
                status.update(states=status["states"]+len(ids),scored=status["scored"]+len(data["scores"]),
                              live_checked=status["live_checked"]+len(data["live"]),updated=utc())
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","scored","live_checked")}),flush=True)
            assert status["states"]==status["target"]
            atomic(output/"ACQUISITION.json",dict(registration=protocol,batches=files,states=status["states"],
                   scored=status["scored"],live_checked=status["live_checked"],finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
