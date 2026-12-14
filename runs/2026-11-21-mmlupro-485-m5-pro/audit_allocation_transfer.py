"""Check a cheap, label-free progress signal and conditional headroom across source populations."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer
from audit_option_trajectory import NUMBER,parsed
from audit_range_fallback import solve
from buy_native_answer import ROOT, SEEDS
from measure_capped_original_tail import source
from measure_stream_review import batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file


def values(text):
    return {v for m in NUMBER.finditer(text) if m.end()<len(text) and (v:=parsed(m.group())) is not None}


def audit(rows,tok):
    ids=sorted(rows)
    arms=np.array([[rows[k][s][0] for k in ids] for s in SEEDS])
    controls=arms[:,:,2,:].sum(axis=1)
    computed=np.zeros((2,len(ids)),bool)
    for j,s in enumerate(SEEDS):
        for kidx,k in enumerate(ids):
            _,q,st=rows[k][s]
            # Compare to the entire prompt including answer choices. Literal repetition cannot count as progress.
            early=tok.decode(st["reasoning"][:64],skip_special_tokens=True)
            computed[j,kidx]=bool(values(early)-values(q["question"]+" "))
    observed={}
    for tag,mask in (("new_numeric_literal",computed),("no_new_numeric_literal",~computed)):
        groups=[]
        for j in range(2):
            x=arms[j,mask[j]]
            groups.append(dict(n=len(x),short=x[:,0].sum(axis=0).tolist(),long=x[:,1].sum(axis=0).tolist(),
                improved=int((x[:,0,0]>x[:,1,0]).sum()),harmed=int((x[:,0,0]<x[:,1,0]).sum())))
        observed[tag]=groups
    selector=np.where(computed[:,:,None],arms[:,:,0],arms[:,:,1]).sum(axis=1).tolist()
    limit=solve(arms[:,:,0],arms[:,:,1],controls,controls[:,0]+1)
    return dict(n=len(ids),observed=observed,short_when_new=selector,original=controls.tolist(),shared_oracle=limit)


def run(root):
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    split=parent/"budget-split"
    first=read(split/"AUDIT.json")["matrix"]
    second=read(split/"mmlu-author-training/AUDIT.json")["rows"]
    orig=read(parent/"AUDIT.json")["matrix"]
    qs,refs=source(root);train={};mmlu={}
    for _,(p,h,field) in refs.items():
        blob=checked_batch(p,h)
        for c in (blob["arms"]["original"] if field=="arms" else blob["arm"])["rows"]:
            k=c["problem_id"];s=c["seed"];z=first[k][str(s)]
            train.setdefault(k,{})[s]=([z["64.160"],z["128.96"],orig[k][str(s)]["original"]],qs[k],c["original_state"])
    for _,(panel,questions,cs,_,_) in batches(root,"source"):
        if panel!="MMLU":continue
        for q,c in zip(questions,cs,strict=True):
            k=q["id"];s=c["seed"];z=second[k][str(s)]
            mmlu.setdefault(k,{})[s]=([z["64.160"],z["128.96"],z["original"]],q,c["original_state"])
    assert len(train)==47 and len(mmlu)==96 and set(train).isdisjoint(mmlu)
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    panels={name:audit(rows,tok) for name,rows in [("paired47",train),("mmlu96",mmlu)]}
    atomic(split/"ALLOCATION_TRANSFER.json",dict(panels=panels,source_47=hash_file(split/"AUDIT.json"),
        source_96=hash_file(split/"mmlu-author-training/AUDIT.json"),seed_order=SEEDS,
        scope="Source diagnostic. A completed numeric literal absent from the offered prompt in the first 64 tokens is an observable cue, including incidental numbers. Conditional branch results replay the two measured trajectories; streaming and real re-batching wall time are unmeasured. Ceiling uses labels and a shared question-level choice, under each seed's half-generation and nonincreasing-total budget."))
    for panel,stats in panels.items():print(panel,stats["short_when_new"],stats["shared_oracle"],flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
