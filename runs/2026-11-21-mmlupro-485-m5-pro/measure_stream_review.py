"""Measure two paid, option-order balanced reads along archived native reasoning streams."""
from pathlib import Path
import fcntl
import sys
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register,review
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_resume16_transfer import panels
from stage_range_training import ROOT,lines

FIRST=64
LAST=192
STUDY="original-stream-review"
SEEDS=(103303,103307)


def batches(root,role):
    word=root/ROOT/"sciq/word-numbers"
    name=PANELS[0 if role=="source" else 1]
    f=root/name
    bank={q["id"]:q for q in lines(f/"cohort.jsonl")}
    for n,h in read(f/"metal/manifest.json")["receipts"].items():
        v=checked_batch(f/"metal/batches"/n,h)["arms"]["original70"]
        yield "MMLU-"+n,("MMLU", [bank[r["problem_id"]] for r in v["rows"]],v["rows"],v["seconds"],h)
    if role=="source":
        bank={q["id"]:q for q in lines(word.parent/"train.jsonl")}
        for n,h in read(word.parent/"paired/AUDIT.json")["receipts"].items():
            if n.startswith("pilot/"):
                v=checked_batch(word.parent/n,h)["arms"]["original"]
                yield "SciQ-"+Path(n).name,("SciQ-pilot",[bank[r["problem_id"]] for r in v["rows"]],v["rows"],v["wall"],h)
    else:
        yield from panels(root,word).items()


def observation(b,question,ids):
    draws=review(b,question,b.tokenizer.decode(list(ids),skip_special_tokens=True),2)
    logits=np.array([np.array(d["logits"])[np.argsort(d["order"])] for d in draws])
    choice=int(logits.mean(axis=0).argmax())
    emit=len(b.encode(options(question)[choice]+"}"))
    return dict(draws=draws,choice=choice,emit=emit,kept=len(ids))


def run(root,role):
    assert role in ("source","transfer")
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,q,plan,_=bind(root)
    study=root/ROOT/STUDY;out=study/role;out.mkdir(exist_ok=True,parents=True)
    if role=="transfer":assert (study/"FROZEN.json").is_file()
    refs=dict(batches(root,role))
    reg=register(out/"REGISTRATION.json",dict(role=role,runner=hash_file(Path(__file__)),review=hash_file(Path(review.__code__.co_filename)),
        original_refs={n:g[-1] for n,g in refs.items()},q=q.sha256,caps=[FIRST,LAST],
        frozen=hash_file(study/"FROZEN.json") if role=="transfer" else None,
        protocol="Ask for the correct letter with first 64, then up to 192 native reasoning tokens as draft notes. Two prompt rotations per read. Use the highest mean of aligned letter logits. A source-fitted five-head ridge estimates changes in correctness and absolute costs for continued reasoning or restarting Original70. Both options pay sunk probes. Continuation shares a live KV stream, no duplicate native prefill, independent evaluator prompts fully paid. Charge one unused speculative token on stream exit and numeric emission on non-original paths. Price selected on source-only question-fold predictions at half-generation and original-total ceilings in each seed; candidate price set 0.1,0.25,0.5,1,2,4 plus always stop. Evaluate other MMLU and exposed science groups after freeze."))
    b=None;receipts={}
    for name,(panel,qs,ctrl,_,h) in refs.items():
        p=out/name
        if not p.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            rows={}
            for v,c in zip(qs,ctrl,strict=True):
                state=c["original_state"];ids=state["reasoning"];k=v["id"]
                assert k==c["problem_id"]==state["problem_id"] and state["question"]==v["question"]
                e=observation(b,v["question"],ids[:FIRST]);late=observation(b,v["question"],ids[:LAST]) if len(ids)>FIRST else None
                rows[k]=dict(early=e,late=late,prompt=len(state["prompt"]),seed=c["seed"],
                             terminal=len(ids)<=FIRST and state["finish_reason"]!="length")
            atomic(p,dict(registration=reg,source=h,rows=rows))
        d=read(p);assert d["registration"]==reg and d["source"]==h
        receipts[name]=hash_file(p)
    atomic(out/"RECEIPTS.json",dict(registration=reg,batches=receipts));print(role,len(receipts),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root,sys.argv[2])
