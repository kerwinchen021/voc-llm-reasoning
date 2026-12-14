"""Fit a stopping threshold to a reasoning-token allowance without correctness labels."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
import portable_voc

MINIMUM=48
CAP=256
TARGET=192


def gaps_for(backend,row):
    ids=row["original_state"]["reasoning"]
    prompt=row["original_state"]["prompt"]
    assert len(ids)<=CAP and len(ids)>MINIMUM
    model=backend.model
    assert model.args.tie_word_embeddings
    # At t prior generated tokens, logits at prompt_length+t-1 predict token ids[t].
    out=model.model(mx.array([prompt+ids[:-1]]))[0,len(prompt)+MINIMUM-1:]
    chosen=mx.array(ids[MINIMUM:])
    embedding=model.model.embed_tokens
    selected=mx.sum(out.astype(mx.float32)*embedding(chosen).astype(mx.float32),axis=-1)
    end=mx.sum(out.astype(mx.float32)*embedding(mx.array([backend.think_end])).astype(mx.float32),axis=-1)
    differences=np.array(selected-end)
    assert len(differences)==len(ids)-MINIMUM and np.all(np.isfinite(differences))
    # Verify selected positions against the actual tied output head, including FP16 rounding.
    points=np.array(sorted({0,len(differences)//2,len(differences)-1}))
    logits=embedding.as_linear(out[mx.array(points)])
    check=logits[mx.arange(len(points)),chosen[mx.array(points)]].astype(mx.float32)-logits[:,backend.think_end].astype(mx.float32)
    err=float(np.max(np.abs(np.asarray(check)-differences[points])))
    assert err<.15
    return dict(n=len(ids),gaps=differences.tolist(),max_checked_logit_error=err)


def charge(record,threshold):
    for t,gap in enumerate(record["gaps"],MINIMUM):
        if gap<=threshold:return t+1
    return record["n"]


def run(root,model_path):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    src=root/"mmlu-author-dev-blind-fusion-replication"/"metal"
    seal=read(src/"manifest.json")
    _,plan,_,_,binding=inputs(root,model_path)
    backend,_,_=v60.gate.backend_for(REG,plan)
    cases={}
    for name,digest in sorted(seal["receipts"].items()):
        batch=checked_batch(src/"batches"/name,digest)
        for row in batch["arms"]["original70"]["rows"]:
            cases[row["problem_id"]+"/"+str(row["seed"])]=gaps_for(backend,row)
    assert len(cases)==192
    seeds=(103303,103307)
    def avg(t):
        return [np.mean([charge(r,t) for k,r in cases.items() if k.endswith("/"+str(s))]) for s in seeds]
    # Smallest threshold on this grid keeping both seed means below the target.
    grid=np.arange(-10,41,.25)
    value=next(float(t) for t in grid if max(avg(t))<=TARGET)
    out=root/"native-thinking-end-development";out.mkdir(exist_ok=True)
    atomic(out/"CALIBRATION.json",dict(cases=cases,threshold=value,mean_reasoning_tokens=avg(value),
        min_tokens=MINIMUM,cap=CAP,target=TARGET,model=binding["files"],registration_sha256=portable_voc.hash_file(src/"manifest.json"),
        runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Calibrate only native reasoning lengths on the older 96-question MMLU development panel. At a decoding step, sample the ordinary token, then replace it with the end-of-thinking token if their logit gap falls below threshold. Both the forced end and the cap are billed. No correctness or held-out labels in threshold selection."))
    print(value,avg(value),flush=True)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
