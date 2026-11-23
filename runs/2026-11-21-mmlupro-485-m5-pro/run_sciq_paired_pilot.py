"""Measure frozen native versus short correction on the registered SciQ science training pilot."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys
import numpy as np
import portable_voc
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_compact_short_text_policy import cheap
from run_native_end_gate import collect
from run_native_entry_dispute_smoke import decide,entry_two
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    f=root/"short-option-rotation-development";p=f/"mmlu-transfer";source=p/"science-training/sciq"
    roster=source/"train.jsonl";design=read(source/"REGISTRATION.json");assert hash_file(roster)==design["roster"]
    qs={q["id"]:q for q in map(json.loads,roster.read_text().splitlines())}
    ids=design["pilot"];assert ids==list(qs)[:8]
    native=f/"live-smoke/MODEL.json";model=read(native);cal=p/"SHORT_TEXT_CALIBRATION.json";w=np.array(read(cal)["weights"])
    q,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent);out=source/"pilot";out.mkdir(exist_ok=True)
    seal=dict(runner=hash_file(Path(__file__)),source=hash_file(source/"REGISTRATION.json"),native=hash_file(native),cal=hash_file(cal),
        model=binding["files"],q=q.sha256,ids=ids,seeds=[103303,103307],short_runner=hash_file(Path(cheap.__code__.co_filename)),
        scope="First registered eight SciQ author training questions. Three physical arms per seed: Original70, native early with two full question letter reads, and trained short-text action. Late short acquisition after native is billed as sum of both arms even when some full-question reads repeat. Separate controls are for pilot diagnosis, not evidence of independent success.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    b=None;hashes={};summary={};paired={}
    for j,s in enumerate(seal["seeds"]):
        path=out/f"000-{s}.json"
        if not path.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            ps=[(Problem(k,qs[k]["question"],qs[k]["answer"],qs[k]["grader"]),s) for k in ids]
            arms={}
            for arm in (("original","early","short") if j==0 else ("short","early","original")):
                t=perf_counter()
                if arm=="short":
                    rows,ledger=cheap(b,v60,ps,w);result=dict(rows=rows,ledger=ledger)
                elif arm=="original":result=baseline(b,q,v60,ps)
                else:
                    rows={}
                    for (prob,_),n in zip(ps,collect(b,v60.short,ps,model["native_threshold"])["rows"],strict=True):
                        ds=entry_two(b,prob.question);i,confidence=decide(model,n,ds);value=options(prob.question)[i]
                        g=n["gen"]+sum(d["generated"] for d in ds)
                        rows[prob.id]=dict(native=n,entry=ds,i=i,p=confidence,answer=r"\boxed{"+value+"}",
                            gen=g,total=g+n["sub"]+sum(d["submitted"] for d in ds))
                    result=dict(rows=rows)
                arms[arm]=dict(result,wall=perf_counter()-t)
            atomic(path,dict(registration=hash_file(reg),arms=arms))
        d=read(path);assert d["registration"]==hash_file(reg);a=d["arms"];summary[s]={};hashes[path.name]=hash_file(path)
        for arm in ("original","early","short"):
            z=Counter();z.update(seconds=a[arm]["wall"])
            for i,k in enumerate(ids):
                v=a[arm]["rows"][i] if arm=="original" else a[arm]["rows"][k]
                if arm=="original":
                    answer=(v["raw"].get("answer") or {}).get("text","");g=v["output_tokens"];t=g+v["input_tokens_submitted"]
                else:
                    answer=v["answer"];g=v["gen"];t=v["total"] if arm=="early" else g+v["sub"]
                right=int(grade_answer(answer,qs[k]["answer"],qs[k]["grader"]).correct)
                z.update(n=1,correct=right,generated=g,total=t)
                paired.setdefault(f"{k}/{s}",{})[arm]=[right,g,t]
            summary[s][arm]=z
        assert summary[s]["original"]["generated"]==a["original"]["generated"]
        assert summary[s]["short"]["generated"]==a["short"]["ledger"]["gen"]
        print(s,summary[s],flush=True)
    for s in seal["seeds"]:
        rows=[v for k,v in paired.items() if k.endswith(f"/{s}")]
        summary[s]["short_after_native"]=dict(fixes=sum(r["short"][0]>r["early"][0] for r in rows),
            spoils=sum(r["short"][0]<r["early"][0] for r in rows),extra_gen=sum(r["short"][1] for r in rows),
            extra_total=sum(r["short"][2] for r in rows))
    atomic(out/"AUDIT.json",dict(independent=False,training_only=True,registration=hash_file(reg),receipts=hashes,by_seed=summary,paired=paired))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
