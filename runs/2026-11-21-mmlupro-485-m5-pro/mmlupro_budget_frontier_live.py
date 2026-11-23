"""Acquire complete, matched v60 controls at additional fixed answer caps."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, late_choice
from mmlupro_v60_submitted_audit import audit_v60
import portable_voc


CAPS=(224,320,512)
NAME="mmlupro-budget-frontier-live"


def measure(backend,q,bank,plan,scorer,ids,seed,cap):
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    pairs=[(bank[qid],seed) for qid in ids]
    meter=RequestLedger(backend)
    start=perf_counter()
    state=v60.checkpoint(meter,pairs,64)
    answers=v60.decode(meter,pairs,state,0.,cap,plan["phase"])
    rows=v60.candidate(meter,q,pairs,state,answers,plan["locked_v60_arm"])
    add_in,add_out=late_choice(backend,v60.short,pairs,state,rows,scorer)
    seconds=perf_counter()-start
    generated=meter.generated+add_out
    assert generated==sum(row["output_tokens"] for row in rows)
    return dict(rows=rows,generated=generated,submitted=meter.submitted+add_in,seconds=seconds)


def run(root,await_blind):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read

    reference=root/"mmlupro-477-route-confirmation"
    short=root/"mmlupro-477-full-batch-development"
    output=root/NAME
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest=output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        control,existing=read(reference/"AUDIT.json"),read(short/"AUDIT.json")
        seal=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,seal)
        protocol=dict(registration=seal,caps=list(CAPS),model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
            runner=portable_voc.hash_file(Path(__file__)),reference=portable_voc.hash_file(reference/"AUDIT.json"),
            source=portable_voc.hash_file(short/"AUDIT.json"),scorer=portable_voc.hash_file(Path(plan["scorer_path"])),
            blind_dependency=await_blind,budget="initial terminal cap; continuation, repair, fallback, and readout paid")
        status=dict(registration=protocol,status="queued" if await_blind else "running",states=0,
                    target=954,model_calls=0,errors=0,started=utc())
        if manifest.exists():
            previous=read(manifest)
            assert previous["registration"]==protocol
            status["started"]=previous["started"]
        atomic(manifest,status)
        try:
            if await_blind:
                previous=root/"mmlupro-blind-restart-development"
                with (previous/"worker.lock").open("a") as prior:
                    fcntl.flock(prior,fcntl.LOCK_EX)
                    result=read(previous/"manifest.json")
                    if (result["status"],result["states"],result["errors"])!=("complete",954,0):
                        raise RuntimeError("Previous local inference worker released its lock without completing.")
            status.update(status="running",active_since=utc())
            atomic(manifest,status)
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            scorer=load_score_module(Path(plan["scorer_path"]))
            warm=backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(8)])
            receipts={}
            for name,checksum in sorted(control["verified_batches"].items()):
                p,r=reference/"batches"/name,short/"batches"/name
                assert portable_voc.hash_file(p)==checksum and portable_voc.hash_file(r)==existing["batch_hashes"][name]
                base,short_batch=read(p),read(r)
                ids,seed=base["ids"],base["seed"]
                assert (ids,seed)==(short_batch["ids"],short_batch["seed"])
                get=output/"batches"/name
                if get.exists():
                    saved=read(get)
                    assert (saved["ids"],saved["seed"],saved["reference"])==(ids,seed,checksum)
                else:
                    order=list(CAPS)
                    random.Random(int(sha256((NAME+"|"+name).encode()).hexdigest()[:12],16)).shuffle(order)
                    saved=dict(ids=ids,seed=seed,reference=checksum,order=order,arms={})
                for cap in saved["order"]:
                    if str(cap) not in saved["arms"]:
                        saved["arms"][str(cap)]=measure(backend,q,bank,plan,scorer,ids,seed,cap)
                        atomic(get,saved)
                    for qid,row in zip(ids,saved["arms"][str(cap)]["rows"],strict=True):
                        assert (row["id"],row["seed"])==(qid,seed)
                        assert v60.short.score(bank[qid],row["accepted"])==row["correct"]
                    status.update(model_calls=status["model_calls"]+len(ids),updated=utc())
                    atomic(manifest,status)
                status.update(states=status["states"]+len(ids),updated=utc())
                receipts[name]=portable_voc.hash_file(get)
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","model_calls","status","errors")}),flush=True)
            assert (status["states"],status["model_calls"])==(954,954*len(CAPS))
            old_inputs=audit_v60(root)
            result={seed:{"Original70":[], "Fixed v60/384":[], **{f"Fixed v60/{cap}":[] for cap in CAPS}} for seed in SEEDS}
            for name,checksum in sorted(receipts.items()):
                r,p,t=reference/"batches"/name,short/"batches"/name,output/"batches"/name
                assert portable_voc.hash_file(t)==checksum
                reference_batch,short_batch,batch=read(r),read(p),read(t)
                seed=batch["seed"]
                n=len(batch["ids"])
                candidates={"Original70":reference_batch["arms"]["original70"],
                    "Fixed v60/384":{**short_batch,"submitted":sum(old_inputs[name]),"seconds":short_batch["wall"]},
                    **{f"Fixed v60/{cap}":batch["arms"][str(cap)] for cap in CAPS}}
                for label,branch in candidates.items():
                    result[seed][label].append([n,sum(x["correct"] for x in branch["rows"]),branch["generated"],
                        branch["submitted"],branch.get("seconds",branch.get("wall"))])
            by_seed={}
            for seed,arms in result.items():
                by_seed[seed]={}
                for label,batches in arms.items():
                    n,h,g,inp,sec=(sum(x) for x in zip(*batches,strict=True))
                    assert n==477
                    by_seed[seed][label]=dict(n=n,correct=h,accuracy_pct=100*h/n,generated_per_question=g/n,
                                             total_per_question=(g+inp)/n,seconds_per_question=sec/n)
            atomic(output/"AUDIT.json",dict(registration=protocol,states=status["states"],batches=receipts,
                by_seed=by_seed,finished=utc(),scope="Complete physical same-question/two-seed fixed v60 ablation. "
                "The cap changes the first terminal generation only. Native prefixes and all later actions execute "
                "with current measured costs. All added arms use the same batches in randomized order. Original70 "
                "and cap 384 are archived physical controls from separate measurement windows. No interpolation as data."))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]),"--after-blind" in sys.argv[2:])
