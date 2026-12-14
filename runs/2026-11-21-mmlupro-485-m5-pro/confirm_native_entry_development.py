"""Finish all 23 ARC-Challenge development questions with the identical frozen route."""
from collections import Counter,defaultdict
import fcntl
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from run_native_end_gate import collect
from run_native_entry_dispute_smoke import decide,entry_two
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder=root/"short-option-rotation-development";smoke=folder/"live-smoke";out=folder/"live-complete";out.mkdir(exist_ok=True)
    before=read(smoke/"AUDIT.json");sr=checked_batch(smoke/"REGISTRATION.json",before["registration"])
    model=checked_batch(smoke/"MODEL.json",sr["model_hash"])
    assert sr["runner"]==hash_file(Path(decide.__code__.co_filename)) and sr["native_source"]==hash_file(Path(collect.__code__.co_filename))
    qm,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    assert sr["model_files"]==binding["files"] and sr["q"]==qm.sha256
    ds=root/"arc-author-train-numeric-development";panel=read(ds/"AUDIT.json")["panels"]["ARC-Challenge"]
    file=ds/panel["file"];assert hash_file(file)==panel["roster_sha256"]
    problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(file)))
    assert len(problems)==23 and [p.id for p in problems[:8]]==sr["ids"]
    orig=root/"arc-short-vote-development";oa=read(orig/"AUDIT.json")
    baseline=root/"native-thinking-end-development";ba=read(baseline/"AUDIT.json")
    previous=checked_batch(folder/"NATIVE_ENTRY_DISPUTES.json",sr["target_receipt"])["fusion_alternatives"]["native_override_on_fused"]["ARC"]["choices"]
    seal=dict(smoke=hash_file(smoke/"AUDIT.json"),model=sr["model_hash"],runner=hash_file(Path(__file__)),roster=hash_file(file),
              design="Complete remaining four original batches in the recorded order, same model and shared implementation. Re-audit the two completed smoke batches in the same summary. All exposed development only.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=hash_file(reg);backend=None;totals=defaultdict(Counter);receipts={};bybatch={}
    for i in range(0,len(problems),8):
        ps=problems[i:i+8]
        for seed in sr["seeds"]:
            name=f"ARC-Challenge-{i//8:03}-{seed}.json";path=(smoke if i==0 else out)/name
            if i==0:
                data=checked_batch(path,before["receipts"][name]);assert data["registration"]==before["registration"]
            else:
                if not path.exists():
                    if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                    start=perf_counter();batch=collect(backend,v60.short,[(p,seed) for p in ps],model["native_threshold"]);rows=[]
                    for p,n in zip(ps,batch["rows"],strict=True):
                        draws=entry_two(backend,p.question);chosen,prob=decide(model,n,draws)
                        value=options(p.question)[chosen]
                        rows.append(dict(id=p.id,seed=seed,native=n,entry=draws,chosen=chosen,probability=prob,value=value,
                            gen=n["gen"]+2,total=n["gen"]+n["sub"]+sum(d["submitted"]+1 for d in draws)))
                    seconds=perf_counter()-start;atomic(path,dict(registration=digest,rows=rows,seconds=seconds))
                data=checked_batch(path,hash_file(path));assert data["registration"]==digest
            receipts[str(path.relative_to(folder))]=hash_file(path)
            control=checked_batch(orig/"batches"/name,oa["receipts"][name])["arms"]["original70"]
            prior=checked_batch(baseline/"batches"/name,ba["receipts"][name])
            s=Counter()
            for p,r,c,n in zip(ps,data["rows"],control["rows"],prior["rows"],strict=True):
                assert p.id==r["id"]==c["problem_id"]==n["id"] and r["seed"]==c["seed"]==n["seed"]==seed
                native=r["native"];ds=r["entry"];chosen,prob=decide(model,native,ds)
                assert r["value"]==options(p.question)[chosen] and chosen==r["chosen"] and abs(prob-r["probability"])<1e-7
                assert len(ds)==2 and all(k["generated"]==1 for k in ds)
                gen=native["length"]+native["readout"]["generated"]+2
                sub=len(native["state"]["prompt"])+native["readout"]["submitted"]+sum(k["submitted"] for k in ds)
                assert gen==r["gen"] and gen+sub==r["total"]
                h=int(grade_answer(r"\boxed{"+r["value"]+"}",p.answer,p.grader).correct)
                s.update(n=1,correct=h,gen=gen,total=gen+sub,original=int(c["correct"]),original_gen=c["output_tokens"],
                         original_total=c["output_tokens"]+c["input_tokens_submitted"],fix=int(h>c["correct"]),spoil=int(h<c["correct"]),
                         native_tokens_match=int(n["state"]["reasoning"]==native["state"]["reasoning"]),
                         matches_replay=int(chosen==previous[f"{p.id}/{seed}"][0]))
            s.update(seconds=data["seconds"],original_seconds=control["seconds"]);totals[seed].update(s);bybatch[name]=s
            print(name,s["correct"],s["gen"],flush=True)
    assert len(receipts)==6 and all(s["n"]==23 for s in totals.values())
    atomic(out/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,stats=totals,by_batch=bybatch,
        scope="Six measured development batches regraded against the same historical Original70 seed/question batches. Complete candidate inference, both entry reads, numeric readout and decision timing. Warm model wall, other-session baseline. No training on the 105-question formal reserve."))
    print(totals)


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development"/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
