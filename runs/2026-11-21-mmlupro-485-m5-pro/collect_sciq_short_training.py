"""Collect only the two actions needed for paired science training, reusing the pilot."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys
import numpy as np
import portable_voc
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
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
    qs={q["id"]:q for q in map(json.loads,roster.read_text().splitlines())};ids=list(qs)
    pilot=source/"pilot";ref=read(pilot/"AUDIT.json");pr=checked_batch(pilot/"REGISTRATION.json",ref["registration"])
    model=checked_batch(f/"live-smoke/MODEL.json",pr["native"])
    w=np.array(checked_batch(p/"SHORT_TEXT_CALIBRATION.json",pr["cal"])["weights"])
    q,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent);assert binding["files"]==pr["model"] and q.sha256==pr["q"]
    out=source/"paired";out.mkdir(exist_ok=True);reg=out/"REGISTRATION.json"
    seal=dict(runner=hash_file(Path(__file__)),pilot=hash_file(pilot/"AUDIT.json"),roster=design["roster"],
        model=binding["files"],native=pr["native"],calibration=pr["cal"],seeds=pr["seeds"],
        groups=[ids[i:i+8] for i in range(0,len(ids),8)],scope="SciQ training only. Reuse pilot actions in the first group. For the remainder record the actual native early and calibrated short actions, with all costs, without rerunning Original70. Order alternates by group and seed; times include each complete arm after initialization.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    b=None;receipts={};summary={};outcomes={}
    for batch,keys in enumerate(seal["groups"]):
        for j,s in enumerate(pr["seeds"]):
            name=f"{batch:03}-{s}.json"
            if batch==0:
                d=checked_batch(pilot/name,ref["receipts"][name]);arms={a:d["arms"][a] for a in ("early","short")}
                receipts["pilot/"+name]=ref["receipts"][name]
            else:
                file=out/name
                if not file.exists():
                    if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                    ps=[(Problem(k,qs[k]["question"],qs[k]["answer"],qs[k]["grader"]),s) for k in keys]
                    arms={}
                    for arm in (("early","short") if (batch+j)%2==0 else ("short","early")):
                        t=perf_counter()
                        if arm=="short":
                            rows,ledger=cheap(b,v60,ps,w);arms[arm]=dict(rows=rows,ledger=ledger,wall=perf_counter()-t)
                        else:
                            rows={}
                            for (problem,_),n in zip(ps,collect(b,v60.short,ps,model["native_threshold"])["rows"],strict=True):
                                ds=entry_two(b,problem.question);i,confidence=decide(model,n,ds);g=n["gen"]+sum(x["generated"] for x in ds)
                                rows[problem.id]=dict(native=n,entry=ds,i=i,p=confidence,answer=r"\boxed{"+options(problem.question)[i]+"}",
                                    gen=g,total=g+n["sub"]+sum(x["submitted"] for x in ds))
                            arms[arm]=dict(rows=rows,wall=perf_counter()-t)
                    atomic(file,dict(registration=hash_file(reg),seed=s,ids=keys,arms=arms))
                d=read(file);assert d["registration"]==hash_file(reg) and d["seed"]==s and d["ids"]==keys
                arms=d["arms"];receipts["paired/"+name]=hash_file(file)
            agg=summary.setdefault(s,Counter())
            for k in keys:
                e=arms["early"]["rows"][k];z=arms["short"]["rows"][k]
                grade=lambda answer:int(grade_answer(answer,qs[k]["answer"],qs[k]["grader"]).correct)
                eh=grade(e["answer"]);sh=grade(z["answer"])
                assert e["gen"]==e["native"]["gen"]+2 and z["gen"]==z["short"]["draft_generated"]+z["short"]["generated"]+len(z["reads"])+z["emit"]
                agg.update(n=1,early=eh,short=sh,fix=int(sh>eh),spoil=int(sh<eh),early_gen=e["gen"],early_total=e["total"],
                           short_gen=z["gen"],short_total=z["gen"]+z["sub"])
                outcomes[f"{k}/{s}"]=dict(early=eh,short=sh,extra_gen=z["gen"],extra_total=z["gen"]+z["sub"])
            agg.update(early_seconds=arms["early"]["wall"],short_seconds=arms["short"]["wall"])
            print(name,agg["n"],flush=True)
    assert len(outcomes)==len(ids)*2
    atomic(out/"AUDIT.json",dict(independent=False,training_only=True,registration=hash_file(reg),receipts=receipts,by_seed=summary,outcomes=outcomes))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
