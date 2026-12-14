"""Collect all four returns with one shared initial trajectory and bounded continuations."""
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import act,bind,register
from measure_native_resume import resumes
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_compact_short_text_policy import cheap
from run_native_entry_dispute_smoke import decide
from stage_range_training import ROOT,lines
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer
from voc_controller.state import State


def terminal16(b,short,model,e,branch):
    n=e["native"];s=State.from_dict(n["state"]);t=branch["suffix"][:15]
    ids=s.reasoning[:-1]+(branch["ordinary"],)+tuple(t)
    reason=branch["finish"] if len(t)==len(branch["suffix"]) else "length"
    state=replace(s,reasoning=ids,text=b.tokenizer.decode(list(ids),skip_special_tokens=True),finish_reason=reason)
    vals=options(s.question)
    prompt=short.complete_state_input(b,state)+b.encode("\n\nFinal answer: "+r"\boxed{")
    ro=readout(b,scorer_for(b),prompt,[b.encode(v+"}") for v in vals],vals)
    i,_=decide(model,dict(length=len(ids),readout=ro),e["entry"])
    return dict(readout=ro,choice=i,kept=1+len(t))


def price(e,short,extension,limited):
    original=e["native"]["readout"]
    base=[e["i"],e["gen"],e["total"]]
    late=[base,base]
    if extension is not None:
        assert e["native"]["forced"] and limited is not None
        late=[]
        for ro,choice,nt in [(limited["readout"],limited["choice"],limited["kept"]),
                             (extension["readout"],extension["choice"],1+len(extension["suffix"]))]:
            gen=e["gen"]-original["generated"]+nt+ro["generated"]
            sub=e["total"]-e["gen"]-original["submitted"]+extension["prefix_submitted"]+ro["submitted"]
            late.append([choice,gen,gen+sub])
    return [base,*late,[short["choice"],short["gen"],short["gen"]+short["sub"]]]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,model=bind(root);p=root/ROOT/"range-training-mixed"
    spec=read(p/"REGISTRATION.json");assert hash_file(p/"training.jsonl")==spec["roster_sha256"]
    qs=lines(p/"training.jsonl");out=p/"actions";out.mkdir(exist_ok=True)
    pilot=read(word.parent/"pilot/REGISTRATION.json")
    w=np.array(checked_batch(word.parents[2]/"SHORT_TEXT_CALIBRATION.json",pilot["cal"])["weights"])
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=hash_file(p/"REGISTRATION.json"),
        dependencies={f.__name__:hash_file(Path(f.__code__.co_filename)) for f in (act,resumes,cheap,decide,readout)},
        q=q.sha256,model=pilot["model"],seeds=[103303,103307],batch_size=8,
        protocol="Measure all four actions; share early trace and nested sampled suffixes in collection. Pay the complete counterfactual branch including resubmitted context and one final read; omit superseded intermediate numeric output for resume16/64. Use unchanged five-head utility/regularization for four predeclared fits: original, science added, tables added, both added. Grouped question CV and exposed development transfer."))
    b=None;hashes={};matrix={}
    for start in range(0,len(qs),8):
        batch=qs[start:start+8]
        for seed in (103303,103307):
            name=f"{start//8:03}-{seed}.json";f=out/name
            if not f.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),seed) for v in batch]
                t=perf_counter();es=act(b,v60.short,ps,model,0)
                for e in es:
                    state=e["native"]["state"]
                    state["prompt"]=list(state["prompt"])
                    state["reasoning"]=list(state["reasoning"])
                extended=resumes(b,v60.short,model,es)
                capped={e["id"]:terminal16(b,v60.short,model,e,extended[e["id"]]) for e in es if e["id"] in extended}
                small,ledger=cheap(b,v60,ps,w)
                atomic(f,dict(registration=reg,early=es,extended=extended,capped=capped,short=small,short_ledger=ledger,collection_seconds=perf_counter()-t))
            rec=read(f);assert rec["registration"]==reg
            hashes[name]=hash_file(f)
            for item,e in zip(batch,rec["early"],strict=True):
                k=item["id"];assert k==e["id"] and e["seed"]==seed
                entries=price(e,rec["short"][k],rec["extended"].get(k),rec["capped"].get(k))
                vals=options(item["question"]);gold=[int(grade_answer(r"\boxed{"+v+"}",item["answer"],item["grader"]).correct) for v in vals]
                assert sum(gold)==1 and all(0<=choice<4 and 0<g<t for choice,g,t in entries)
                matrix.setdefault(k,{})[seed]=[[gold[i],g,t] for i,g,t in entries]
            print(name,flush=True)
    assert len(matrix)==len(qs) and all(len(a)==2 for a in matrix.values())
    atomic(out/"MATRIX.json",dict(training_only=True,registration=reg,receipts=hashes,arms=["early","resume16","resume64","short"],
        columns=["correct","generated","submitted_plus_generated"],matrix=matrix))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
