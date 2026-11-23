"""Audit two early cutoffs on the source pilot's actual Original70 reasoning streams."""
from dataclasses import replace
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import ROOT,lines
from voc_baseline.grading import grade_answer
from voc_controller.state import State


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root);src=word.parent
    out=root/ROOT/"range-training-mixed/original-prefix";out.mkdir(exist_ok=True)
    inputs={n:h for n,h in read(src/"paired/AUDIT.json")["receipts"].items() if n.startswith("pilot/")}
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=inputs,q=q.sha256,caps=[64,128],
        scope="Source training pilot only, physical numeric read on stored first Original70 trajectory, cut before any later interventions. Count original prompt, actually retained prefix, full resubmitted question+prefix and candidate readout. No whole-policy timing claim. Advance if at least one cap gains one correct and saves half generated per seed with no total increase."))
    bank={v["id"]:v for v in lines(src/"train.jsonl")};b=None;stats={};hashes={}
    for n,h in inputs.items():
        s=Path(n).stem.split("-")[-1]
        raw=checked_batch(src/n,h)["arms"]["original"]["rows"];f=out/Path(n).name
        if not f.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter();pieces={}
            for r in raw:
                st=State.from_dict(r["original_state"]);vals=options(st.question);item={}
                for cap in (64,128):
                    keep=st.reasoning[:cap]
                    current=replace(st,reasoning=keep,text=b.tokenizer.decode(list(keep),skip_special_tokens=True),
                                    finish_reason=st.finish_reason if len(keep)==len(st.reasoning) else "length")
                    prompt=v60.short.complete_state_input(b,current)+b.encode("\n\nFinal answer: "+r"\boxed{")
                    res=readout(b,scorer_for(b),prompt,[b.encode(v+"}") for v in vals],vals)
                    gen=len(keep)+res["generated"];total=gen+len(st.prompt)+res["submitted"]
                    item[str(cap)]=dict(kept=len(keep),readout=res,text=r"\boxed{"+vals[res["choice"]]+"}",gen=gen,total=total)
                pieces[r["problem_id"]]=item
            atomic(f,dict(registration=reg,source=h,rows=pieces,read_seconds=perf_counter()-start))
        d=read(f);assert d["registration"]==reg and d["source"]==h
        hashes[f.name]=hash_file(f);summaries=np.zeros((3,3),int)
        for r in raw:
            k=r["problem_id"];v=bank[k]
            hit=lambda t:int(grade_answer(t,v["answer"],v["grader"]).correct)
            summaries[0]+=[hit((r["raw"].get("answer") or {}).get("text","")),r["output_tokens"],r["output_tokens"]+r["input_tokens_submitted"]]
            for j,c in enumerate(("64","128"),1):
                a=d["rows"][k][c];summaries[j]+=[hit(a["text"]),a["gen"],a["total"]]
        assert len(raw)==8
        stats[s]=dict(zip(("original","64","128"),summaries.tolist(),strict=True))
    passes=[c for c in ("64","128") if all(u[c][0]>u["original"][0] and 2*u[c][1]<=u["original"][1]
            and u[c][2]<=u["original"][2] for u in stats.values())]
    atomic(out/"AUDIT.json",dict(registration=reg,receipts=hashes,n=8,by_seed=stats,eligible_caps=passes))
    print(stats,passes)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
