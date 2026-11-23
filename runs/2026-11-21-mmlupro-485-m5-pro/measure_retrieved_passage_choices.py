"""Measure two position-rotated letter reads conditioned on query-selected source sentences."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
from time import perf_counter
import fcntl
import json
import math
import re
import sys

import numpy as np
import portable_voc
from fit_passage_value_action import words, SPLIT
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from probe_rotated_short_options import block_logits


def retrieve(question):
    body = re.sub(r"\s+Express the answer in [^.]{1,50}\.\s*$","",stem(question)).strip()
    body = re.sub(r"(?<=[.!?])(?=[A-Z])"," ",body)
    parts = [s.strip() for s in SPLIT.split(body) if s.strip()]
    if len(parts)<2:
        return body, "", []
    query=parts[-1]
    passage=parts[:-1];need=words(query)
    terms=[words(s) for s in passage]
    df=Counter(t for ts in terms for t in ts)
    scores=[sum(math.log1p(len(passage)/df[t]) for t in ts & need)/max(1,len(ts))**.35 for ts in terms]
    best=sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:2]
    selected=sorted({j for i in best if scores[i]>0 for j in (i-1,i,i+1) if 0<=j<len(passage)})
    if not selected:
        selected=list(range(max(0,len(passage)-3),len(passage)))
    return query,". ".join(passage[i] for i in selected),selected


def display(v):
    try:n=Fraction(v)
    except (ValueError,ZeroDivisionError):return v
    den=n.denominator
    for prime in (2,5):
        while den%prime==0:den//=prime
    if den==1 and n.denominator!=1 and n.denominator<=10000:
        places=max(len(str(n.denominator))*3,6)
        decimal=f"{n.numerator/n.denominator:.{places}f}".rstrip("0").rstrip(".")
        if Fraction(decimal)==n:return f"{decimal} ({v})"
    return v


def capture(backend,question):
    query,context,indices=retrieve(question)
    values=options(question)
    letters=[backend.encode(" "+k) for k in "ABCD"]
    assert len(values)==4 and all(len(x)==1 for x in letters)
    cases=[]
    for offset in (0,2):
        order=[(k+offset)%4 for k in range(4)]
        menu="\n".join(f"{key}. {display(values[k])}" for key,k in zip("ABCD",order))
        txt=(f"Passage excerpts:\n{context}\n\n" if context else "")+"Question: "+query
        txt+="\n\nChoose the correct numerical answer. Reply with its letter.\n"+menu
        cases.append((backend.prepare_control(txt)+backend.encode("Answer:"),[x[0] for x in letters],order))
    start=perf_counter()
    logits=block_logits(backend,cases);seconds=perf_counter()-start
    return dict(sentences=indices,draws=[dict(order=o,logits=x.tolist(),generated=1,submitted=len(p),
           choice=o[int(np.argmax(x))]) for (p,_,o),x in zip(cases,logits)],padded_input=2*max(len(c[0]) for c in cases),
           seconds=seconds)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder=root/"short-option-rotation-development/mmlu-transfer/retrieved";folder.mkdir(exist_ok=True)
    _,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    arc=root/"arc-author-train-numeric-development"
    arc_src=read(arc/"AUDIT.json")["panels"]["ARC-Challenge"]
    paths=[root/p/"cohort.jsonl" for p in PANELS]+[arc/arc_src["file"]]
    seal=dict(independent=False,model=binding["files"],runner=portable_voc.hash_file(Path(__file__)),
        sources={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths},rotations=[0,2],
        scope="Two MMLU development rosters and the existing ARC-Challenge development roster. Use only the presented question. Use two top BM25-like lexical sentence overlaps and immediate neighbours; keep exact numerical options, adding exact terminating decimals where possible. No label or stored outcomes in either model prompt.")
    reg=folder/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=portable_voc.hash_file(reg);backend=None;receipts={}
    for path,group in zip(paths,("old","fresh","ARC"),strict=True):
        roster=[json.loads(l) for l in path.read_text().splitlines()]
        for i in range(0,len(roster),8):
            chunk=roster[i:i+8];p=folder/f"{group}-{i:03}.json"
            if not p.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                t=perf_counter()
                observations={q["id"]:capture(backend,q["question"]) for q in chunk}
                atomic(p,dict(registration=digest,records=observations,seconds=perf_counter()-t))
            d=read(p)
            assert d["registration"]==digest and list(d["records"])==[q["id"] for q in chunk]
            receipts[p.name]=portable_voc.hash_file(p)
        print(group,len(roster),flush=True)
    atomic(folder/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
