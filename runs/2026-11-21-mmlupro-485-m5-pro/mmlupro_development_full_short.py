"""Acquire the full-group v60 arm on the now-exposed 477-question development pool."""

import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_route_confirmation import REG, SEEDS, late_choice
from mathbench_choice_readout import load_score_module
import portable_voc


def run(source,out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    report=read(source/"AUDIT.json")
    prev=read(source/"manifest.json")
    assert prev["registration"]==lock and prev["status"]=="complete" and prev["states"]==954
    scorer_path=Path(plan["scorer_path"])
    scorer=load_score_module(scorer_path)
    out.mkdir(parents=True,exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    manifest=out/"manifest.json"
    with (out/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registered={
            "source_audit_sha256":portable_voc.hash_file(source/"AUDIT.json"),
            "source_registration_sha256":lock,
            "code_sha256":portable_voc.hash_file(Path(__file__)),
            "target":954,"seeds":list(SEEDS),
            "method":"On the previously measured 477 questions, run v60 with fixed late numerical readout on the entire previously recorded control group. Reuse Original70 from the earlier verified full groups. The cohorts and labels are exposed for development only.",
            "timing":"Record physical v60 timings for this replay. Timings come from a different measurement window from the archived control.",
        }
        if manifest.exists():
            assert read(manifest)["plan"]==registered
        backend,router,bank=v60.gate.backend_for(REG,plan)
        assert set(bank)==set(plan["ids"])
        info=dict(plan=registered,status="running",errors=0,states=0,started=utc())
        atomic(manifest,info)
        warm=backend.prepare("What is two plus three?")
        try:
            backend.generate_many([(warm,24,103329+i,True) for i in range(8)])
            for name,h in sorted(report["verified_batches"].items()):
                origin=source/"batches"/name
                assert portable_voc.hash_file(origin)==h
                batch=read(origin)
                ids,seed=batch["ids"],batch["seed"]
                target=out/"batches"/name
                if not target.exists():
                    pairs=[(bank[q],seed) for q in ids]
                    meter=RequestLedger(backend)
                    start=perf_counter()
                    states=v60.checkpoint(meter,pairs,64)
                    answers=v60.decode(meter,pairs,states,0.,v60.FIRST_CAP,plan["phase"])
                    rows=v60.candidate(meter,router,pairs,states,answers,plan["locked_v60_arm"])
                    original_v60=[(row["accepted"],row["correct"]) for row in rows]
                    inputs,outputs=late_choice(backend,v60.short,pairs,states,rows,scorer)
                    wall=perf_counter()-start
                    for row,(accepted,correct) in zip(rows,original_v60,strict=True):
                        row.update(v60_before_readout=accepted,v60_before_readout_correct=correct)
                    assert sum(row["output_tokens"] for row in rows)==meter.generated+outputs
                    atomic(target,dict(ids=ids,seed=seed,source_batch=h,rows=rows,
                                       generated=meter.generated+outputs,submitted=meter.submitted+inputs,wall=wall))
                saved=read(target)
                assert (saved["ids"],saved["seed"],saved["source_batch"])==(ids,seed,h)
                info["states"]+=len(ids)
                atomic(manifest,info)
                print(json.dumps({k:info[k] for k in ("states","errors")}),flush=True)
            assert info["states"]==954
            info["status"]="complete"
        except BaseException as error:
            info.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            info["updated"]=utc()
            atomic(manifest,info)
        audit(source,out,bank)


def audit(source,out,bank):
    from collections import defaultdict
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent, read

    report=read(source/"AUDIT.json")
    sums=defaultdict(lambda:[0,0,0,0,0,0])
    hashes={}
    for name,h in sorted(report["verified_batches"].items()):
        path=out/"batches"/name
        hashes[name]=portable_voc.hash_file(path)
        alt=read(path)
        original=read(source/"batches"/name)
        assert (alt["ids"],alt["seed"],alt["source_batch"])==(original["ids"],original["seed"],h)
        seed=alt["seed"]
        for q,o,n in zip(alt["ids"],original["arms"]["original70"]["rows"],alt["rows"],strict=True):
            assert (n["problem_id"],n["seed"])==(q,seed)
            old_hit,old_cost=parent.regrade(o,bank[q])
            hit=v60.short.score(bank[q],n["accepted"])
            before=v60.short.score(bank[q],n["v60_before_readout"])
            assert hit==n["correct"] and before==n["v60_before_readout_correct"]
            assert sum(n["ledger"].values())==n["output_tokens"]
            values=(1,old_hit,old_cost,int(before),int(hit),n["output_tokens"])
            for i,value in enumerate(values):
                sums[seed][i]+=value
        assert alt["generated"]==sum(r["output_tokens"] for r in alt["rows"])
    results={}
    for seed,(n,base,bcost,before,hit,cost) in sums.items():
        assert n==477
        results[seed]=dict(n=n,original_correct=base,plain_v60_correct=before,
                           v60_readout_correct=hit,readout_net=hit-before,
                           accuracy_delta_pp=100*(hit-base)/n,
                           generated_savings_pct=100*(1-cost/bcost),
                           original_generated=bcost,v60_readout_generated=cost)
    atomic(out/"AUDIT.json",{"by_seed":results,"batch_hashes":hashes,
                             "scope":"Development-only full-batch endpoint measurements."})
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))

