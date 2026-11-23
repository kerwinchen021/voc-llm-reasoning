"""Measure frozen early inference and paid disagreement reviews on the new training rows."""
import fcntl
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import portable_voc
from fuse_short_entry_answers import aligned
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_rotated_short_options import block_logits
from run_native_end_gate import collect
from run_native_entry_dispute_smoke import decide, entry_two
from voc_baseline.data import Problem


def review(backend, question, notes, count):
    vals = options(question)
    ids = [backend.encode(" "+c) for c in "ABCD"]
    assert len(vals)==4 and all(len(v)==1 for v in ids)
    tokens=[v[0] for v in ids]
    cases=[]
    for shift in range(count):
        order=[(i+shift)%4 for i in range(4)]
        menu="\n".join(f"{c}. {vals[i]}" for c,i in zip("ABCD",order,strict=True))
        txt=stem(question)+"\n\nDraft notes (may contain errors):\n"+notes+"\n\nSelect the correct answer. Respond with its letter only.\n"+menu
        cases.append((backend.prepare_control(txt)+backend.encode("Answer:"),tokens,order))
    rows=[]
    for (prompt,_,order),x in zip(cases,block_logits(backend,cases),strict=True):
        j=int(x.argmax())
        rows.append(dict(order=order,logits=x.tolist(),choice=order[j],submitted=len(prompt),generated=1,selected_token=tokens[j]))
    return rows


def act(b,short,ps,model,count):
    rows=[]
    for (p,seed),n in zip(ps,collect(b,short,ps,model["native_threshold"])["rows"],strict=True):
        ds=entry_two(b,p.question)
        i,confidence=decide(model,n,ds)
        draws=[]
        if count and n["readout"]["choice"]!=int(aligned(ds).argmax()):
            notes=b.tokenizer.decode(n["state"]["reasoning"],skip_special_tokens=True)
            draws=review(b,p.question,notes,count)
        gen=n["gen"]+sum(d["generated"] for d in ds)
        total=gen+n["sub"]+sum(d["submitted"] for d in ds)
        rows.append(dict(id=p.id,seed=seed,native=n,entry=ds,i=i,confidence=confidence,draws=draws,
                         gen=gen,total=total))
    return rows


def bind(root):
    f=root/"short-option-rotation-development"
    src=f/"mmlu-transfer/science-training/sciq"
    q,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    pilot=read(src/"pilot/REGISTRATION.json")
    assert binding["files"]==pilot["model"] and q.sha256==pilot["q"]
    return src/"word-numbers",q,plan,checked_batch(f/"live-smoke/MODEL.json",pilot["native"])


def roster(folder,role):
    spec=read(folder/"REGISTRATION.json");p=folder/(role+".jsonl")
    assert hash_file(p)==spec["rosters"][role]
    return list(map(json.loads,p.read_text().splitlines()))


def register(path,content):
    if path.exists():assert read(path)==content
    else:atomic(path,content)
    return hash_file(path)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder,q,plan,model=bind(root)
    qs=roster(folder,"training")
    dest=folder/"training";dest.mkdir(exist_ok=True)
    reg=register(dest/"REGISTRATION.json",dict(source=hash_file(folder/"REGISTRATION.json"),runner=hash_file(Path(__file__)),q=q.sha256,
        native=hash_file(root/"short-option-rotation-development/live-smoke/MODEL.json"),seeds=[103303,103307],scope="Training only. Physically run frozen early plus all four rotations on disagreements. Store logits, actual tokens and full component wall. Inference receives an unrelated answer placeholder."))
    b=None;receipts={}
    for start in range(0,len(qs),8):
        batch=qs[start:start+8]
        for seed in (103303,103307):
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),seed) for v in batch]
            name=f"{start//8:03}-{seed}.json";p=dest/name
            if not p.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                t=perf_counter();rows=act(b,v60.short,ps,model,4);wall=perf_counter()-t
                atomic(p,dict(registration=reg,rows=rows,seconds=wall))
            raw=read(p);assert raw["registration"]==reg and [r["id"] for r in raw["rows"]]==[v["id"] for v in batch]
            assert all(r["seed"]==seed for r in raw["rows"])
            receipts[name]=hash_file(p)
        print("training",min(start+8,len(qs)),"/",len(qs),flush=True)
    atomic(dest/"AUDIT.json",dict(registration=reg,receipts=receipts,questions=len(qs),states=2*len(qs),independent=False))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
