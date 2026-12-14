"""Collect contemporaneous Original70 and fixed16 returns on source questions with missing long-action labels."""
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import portable_voc
from audit_original_replacement import call_ledger
from collect_sciq_word_reviews import bind, register, roster
from fit_range_actions import sources
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import run_batch
from stage_range_training import ROOT, lines
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def training(root):
    folder=root/ROOT;src=folder/"sciq";word=src/"word-numbers";extra=folder/"range-training-mixed"
    groups={"digit":lines(src/"train.jsonl"),"word":roster(word,"training")}
    for r in lines(extra/"training.jsonl"):
        groups.setdefault("table" if r["training_group"]=="table" else "length",[]).append(r)
    pilot=set(read(src/"REGISTRATION.json")["pilot"])
    chosen={}
    for g,rows in groups.items():
        eligible=[r for r in rows if r["id"] not in pilot]
        chosen[g]=sorted(eligible,key=lambda r:sha256(("original-coverage-v1/"+r["id"]).encode()).digest())[:4]
    assert len({r["id"] for rows in chosen.values() for r in rows})==16
    return chosen


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,qmodel,plan,model=bind(root)
    out=root/ROOT/"range-training-mixed"/"original-pairs";out.mkdir(exist_ok=True)
    groups=training(root)
    qs=[row for t in zip(*groups.values(),strict=True) for row in t]
    form={r["id"]:g for g,rs in groups.items() for r in rs}
    archive={r["id"]:r for r in sources(root)}
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),baseline=hash_file(Path(baseline.__code__.co_filename)),
        short=hash_file(Path(run_batch.__code__.co_filename)),q=qmodel.sha256,ids={g:[r["id"] for r in rs] for g,rs in groups.items()},
        source=[hash_file(root/ROOT/p) for p in ("sciq/train.jsonl","sciq/word-numbers/training.jsonl","range-training-mixed/training.jsonl")],
        seeds=[103303,103307],batch=8,scope="Four author-training questions per source form. Exclude previous eight SciQ pilot questions with common long-action labels. Pair complete Original70 and fixed16 in same physical batch, counterbalance arms across batch/seed. Save all control trajectories, cost ledgers and per-arm wall; grade masked inference after completion. These are training returns, no use of held-out task labels."))
    backend=None;receipts={};results={};states={}
    for batch,start in enumerate(range(0,len(qs),8)):
        group=qs[start:start+8]
        for j,s in enumerate((103303,103307)):
            order=["original","fixed16"] if (batch+j)%2==0 else ["fixed16","original"]
            name=f"{batch:03d}-{s}.json";file=out/name
            if not file.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in group]
                arms={}
                for a in order:
                    tick=perf_counter()
                    data=baseline(backend,qmodel,v60,ps) if a=="original" else dict(rows=run_batch(backend,v60.short,ps,model))
                    data["wall"]=perf_counter()-tick;arms[a]=data
                atomic(file,dict(registration=reg,order=order,seed=s,arms=arms))
            raw=read(file);assert raw["registration"]==reg and raw["order"]==order and raw["seed"]==s
            receipts[name]=hash_file(file);outcomes=results.setdefault(str(s),dict(original=Counter(),fixed16=Counter()))
            for a in order:
                which=raw["arms"][a]
                outcomes[a]["seconds"]+=which["wall"]
                for v,row in zip(group,which["rows"],strict=True):
                    k=v["id"]
                    if a=="original":
                        assert row["problem_id"]==k and row["seed"]==s
                        ledger=call_ledger(row);g=sum(n for _,n in ledger);total=g+sum(n for n,_ in ledger)
                        text=(row["raw"].get("answer") or {}).get("text","")
                    else:
                        assert row["id"]==k and row["seed"]==s
                        g=len(row["initial"]["reasoning"])+int(row["forced"])+len(row["suffix"])+row["readout"]["generated"]+sum(d["generated"] for d in row["entry"])
                        total=g+len(row["initial"]["prompt"])+row["resubmitted"]+row["readout"]["submitted"]+sum(d["submitted"] for d in row["entry"])
                        assert (g,total)==(row["gen"],row["total"]);text=row["text"]
                    hit=int(grade_answer(text,v["answer"],v["grader"]).correct)
                    outcomes[a].update(n=1,correct=hit,gen=g,total=total)
                    z=states.setdefault(k,dict(group=form[k],seeds={}))["seeds"].setdefault(str(s),{})
                    z[a]=[hit,g,total]
                    if a=="fixed16":z["historical_fixed16"]=archive[k]["outcomes"][j][1]
            print(name,flush=True)
    atomic(out/"AUDIT.json",dict(training_only=True,independent=False,registration=reg,receipts=receipts,results=results,states=states))
    print(results,flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
