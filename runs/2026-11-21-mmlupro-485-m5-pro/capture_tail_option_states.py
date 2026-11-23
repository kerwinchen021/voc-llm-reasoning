"""Capture numerical option states in the same shared-cache scoring pass at cap 96."""
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.inference import Generation


def capture(b,ctx,choices):
    # Retain the same numerical work and padding layout as the registered MLX log_scores.
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache,make_prompt_cache
    model=b.model;caches=make_prompt_cache(model)
    first=model.model(mx.array([ctx]),cache=caches)[0,-1]
    head=model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    logits=head(first).astype(mx.float32)
    scores=np.asarray(logits[mx.array([v[0] for v in choices])]-mx.logsumexp(logits)).copy()
    width=max(map(len,choices))-1
    assert width>0
    forks=[]
    for entry in caches:
        assert isinstance(entry,KVCache)
        k,v,n=entry.state
        fork=KVCache()
        fork.state=(mx.broadcast_to(k[:,:,:n,:],(len(choices),*k[:,:,:n,:].shape[1:])),
                    mx.broadcast_to(v[:,:,:n,:],(len(choices),*v[:,:,:n,:].shape[1:])),n)
        forks.append(fork)
    hidden=model.model(mx.array([c[:-1]+[0]*(width-len(c)+1) for c in choices]),cache=forks)
    where=[(i,j,t) for i,c in enumerate(choices) for j,t in enumerate(c[1:])]
    ii,jj,tt=[mx.array(v) for v in zip(*where,strict=True)]
    logits=head(hidden[ii,jj]).astype(mx.float32)
    step=logits[mx.arange(len(where)),tt]-mx.logsumexp(logits,axis=1)
    np.add.at(scores,np.asarray(ii),np.asarray(step))
    end=np.stack([np.asarray(hidden[i,len(c)-2] if len(c)>1 else first) for i,c in enumerate(choices)])
    return scores/np.array([len(c) for c in choices]),end,np.asarray(first)


def context(b,r,cap,phase):
    st=r["original_state"];raw=r["raw"]
    if raw["action"]=="STOP":ctx=st["prompt"]+st["reasoning"]
    else:
        step=raw["continuation"];ids=step["token_ids"];ctx=raw["intervention_prefix_token_ids"]
        if phase=="intervention":
            flags=step["finish_reason"] if len(ids)==cap else "length"
            return ctx[:len(ctx)-len(ids)]+ids[:cap]+b.finalization_suffix(Generation([],"",flags,0.))+b.encode(CUE)
        cap-=len(ids);assert cap>0
    assert phase=="answer"
    return ctx+raw["finalization_token_ids"]+raw["answer"]["token_ids"][:cap]+b.encode(CUE)


def run(root):
    parent=study_dir(root);src=parent/"native-tail";out=src/"hidden96";out.mkdir(exist_ok=True)
    reg=read(parent/"REGISTRATION.json");ids=reg["training"];seeds=reg["seeds"]
    raw_audit=read(src/"AUDIT.json")
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),tail=hash_file(src/"AUDIT.json"),
        ids=ids,seeds=seeds,scope="256 historical source questions; cap 96 after native gate. On open numeric reads, capture frozen base-model final hidden state after each candidate numeric suffix up to its closing-brace prediction, and the common prefill state. Closed native answers stay as measured. Same branches, causal tokens, shared KV, logits and padding as live arithmetic readout. Verify scores, choice, submitted tokens per state. No reference labels in representation pass."))
    questions={q["id"]:q["question"] for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    refs={}
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        f=Path(name);assert hash_file(f)==h
        for r in read(f)["arms"]["original70"]["rows"]:
            if r["problem_id"] in questions:refs[r["problem_id"],r["seed"]]=r
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;receipts={};worst=0.;records=0;wall=0.
    for s in seeds:
        for off in range(0,len(ids),8):
            base=f"{off//8:02d}-{s}";source=src/(base+".json");dest=out/(base+".npz")
            assert hash_file(source)==raw_audit["receipts"][source.name];batch=read(source)
            if not dest.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                tick=perf_counter();keys=[];states=[];common=[];err=[]
                for k in ids[off:off+8]:
                    z=batch["rows"][k]["96"];ro=z["read"]
                    if ro is None:continue
                    values=questions[k].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    choices=[b.encode(v+"}") for v in values];ctx=context(b,refs[k,s],96,z["phase"])
                    assert len(ctx)+5*(max(map(len,choices))-1)==ro["submitted"]
                    scores,end,first=capture(b,ctx,choices)
                    distance=float(np.max(np.abs(scores-ro["scores"])))
                    assert distance<1.e-4 and int(scores.argmax())==ro["choice"],(base,k,distance)
                    keys.append(k);states.append(end.astype(np.float16));common.append(first.astype(np.float16));err.append(distance)
                tmp=dest.with_suffix(".tmp")
                with tmp.open("wb") as f:np.savez_compressed(f,registration=seal,ids=keys,end=states,context=common,error=err,seconds=perf_counter()-tick)
                os.replace(tmp,dest)
            with np.load(dest,allow_pickle=False) as d:
                assert d["registration"].item()==seal
                records+=len(d["ids"]);worst=max(worst,max(d["error"],default=0.));wall+=d["seconds"].item()
            receipts[dest.name]=hash_file(dest)
    atomic(out/"CAPTURE.json",dict(registration=seal,receipts=receipts,open_states=records,max_logit_error=worst,component_seconds=wall))
    print(records,worst,wall)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(root)
