"""Meter two paid letter reads on the question before selecting any reasoning action."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_rotated_short_options import block_logits
from run_native_entry_dispute_smoke import entry_two,stem
from run_resume16_transfer import panels
from stage_range_training import lines


def measure(b,question):
    vals=options(question)
    if len(vals)==4:return entry_two(b,question)
    assert len(vals)==5
    letters="ABCDE"
    tokens=[b.encode(" "+c) for c in letters];assert all(len(v)==1 for v in tokens)
    cases=[]
    for shift in (0,1):
        order=[(i+shift)%5 for i in range(5)]
        menu="\n".join(f"{c}. {vals[i]}" for c,i in zip(letters,order,strict=True))
        txt=stem(question)+"\n\nSelect the correct answer. Respond with its letter only.\n"+menu
        cases.append((b.prepare_control(txt)+b.encode("Answer:"),[v[0] for v in tokens],order))
    result=[]
    for (prompt,ids,order),scores in zip(cases,block_logits(b,cases),strict=True):
        best=int(scores.argmax())
        result.append(dict(order=order,logits=scores.tolist(),submitted=len(prompt),generated=1,choice=order[best],selected_token=ids[best]))
    return result


def features(draws):
    logits=np.stack([np.array(d["logits"])[np.argsort(d["order"])] for d in draws]);p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True);avg=p.mean(axis=0);rank=np.sort(avg)
    return np.r_[rank[-1],rank[-1]-rank[-2],-(avg*np.log(avg+1.e-12)).sum(),p[0].argmax()==p[1].argmax(),
                 abs(p[0]-p[1]).sum(),np.min(np.max(p,axis=1)),np.max(np.max(p,axis=1))]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,qmodel,plan,_=bind(root)
    study=root/ROOT/REL/"common-menu";out=study/"early-probe";out.mkdir(exist_ok=True)
    tr=read(study/"TRAINING.json")["rows"];mt=read(study/"program-check/paired/AUDIT.json")["rows"]
    qs={k:(r["group"],r["question"]) for k,r in tr.items()}
    qs.update({k:("math24",r["question"]) for k,r in mt.items()})
    dev={q["id"]:("MathQA",q["question"]) for q in lines(study.parent.parent/"prospective-math/cohort.jsonl")}
    for panel,rows,_,_,_ in panels(root,word).values():dev.update({q["id"]:(panel,q["question"]) for q in rows})
    assert len(qs)==119 and len(dev)==80 and set(qs).isdisjoint(dev)
    qs.update(dev)
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),four=hash_file(Path(entry_two.__code__.co_filename)),
        source=hash_file(study/"TRAINING.json"),math=hash_file(study/"program-check/paired/AUDIT.json"),
        deployed=hash_file(study/"live/VERIFIED.json"),original=qmodel.sha256,
        scope="119 source and 80 exposed development questions. Before generating any reasoning, measure the same two cyclic greedy letter reads, with four or all five options. Deterministic logits are shared across seeds; pay both input contexts and two emitted scores in each deployment. No gold or formal prompts used."))
    backend=None;receipts={};results={}
    keys=sorted(qs)
    for off in range(0,len(keys),8):
        group=keys[off:off+8];f=out/f"{off//8:03d}.json"
        if not f.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            tick=perf_counter();rows={}
            for k in group:rows[k]=measure(backend,qs[k][1])
            atomic(f,dict(registration=seal,rows=rows,wall=perf_counter()-tick))
        d=read(f);assert d["registration"]==seal and list(d["rows"])==group
        receipts[f.name]=hash_file(f)
        for k,draws in d["rows"].items():
            g=sum(z["generated"] for z in draws);t=g+sum(z["submitted"] for z in draws)
            assert len(draws)==2 and g==2
            results[k]=dict(group=qs[k][0],features=features(draws).tolist(),gen=g,total=t)
    atomic(out/"AUDIT.json",dict(registration=seal,receipts=receipts,rows=results))
    print(len(results),"questions",sum(v["gen"] for v in results.values()),"letter tokens")

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
