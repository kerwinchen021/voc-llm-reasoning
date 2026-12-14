"""Measure the same grounded calculation action with numerical demonstrations removed."""

from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_exact_correction import CAP, JOB, PROMPTS, RULES, TEMPERATURE, roots, stem, verify
from mmlupro_route_confirmation import REG
import portable_voc


def measure(backend, short, bank, fast):
    from voc_baseline.inference import derived_seed

    results=[None]*len(fast["ids"])
    slots=[]
    requests=[]
    sampling=replace(backend.sampling,temperature=TEMPERATURE)
    for i,(qid,row) in enumerate(zip(fast["ids"],fast["rows"],strict=True)):
        problem=bank[qid]
        if (row["answer"] or {}).get("finish_reason") in (None,"length") or not roots(problem.question):
            continue
        raw=PROMPTS["decompose"]+RULES+"Problem: "+stem(problem.question)
        prompt=backend.prepare_control(raw)+backend.encode("Calculation:\n")
        seed=derived_seed(fast["seed"],qid,JOB+":decompose")
        requests.append((prompt,CAP,seed,False,sampling))
        slots.append((i,problem))
    start=perf_counter()
    draws=backend.generate_many(requests)
    elapsed=perf_counter()-start
    for (i,problem),request,draw in zip(slots,requests,draws,strict=True):
        proof,reason=verify(problem.question,draw.text,draw.finish_reason)
        hit=int(short.score(problem,r"\boxed{"+proof["choice"]+"}")) if proof else None
        results[i]=dict(generated=len(draw.token_ids),submitted=len(request[0]),draw=asdict(draw),
                        proof=proof,reason=reason,correct=hit)
    return results,elapsed


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    source=root/"mmlupro-477-full-batch-development"
    out=root/"mmlupro-exact-no-example-development"
    (out/"batches").mkdir(parents=True,exist_ok=True)
    path=out/"manifest.json"
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        registration=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,registration)
        protocol=dict(registration=registration,runner=portable_voc.hash_file(Path(__file__)),
                      parser=portable_voc.hash_file(Path(verify.__code__.co_filename)),model=portable_voc.MODEL_SHA,
                      q=portable_voc.Q_SHA,cap=CAP,temperature=TEMPERATURE,
                      primary=portable_voc.hash_file(source/"AUDIT.json"),removed_demonstration="decompose",
                      paired_decode_seed=JOB+":decompose")
        state=dict(registration=protocol,status="running",started=utc(),states=0,target=954,
                   attempts=0,proofs=0,errors=0)
        if path.exists():
            previous=read(path)
            assert previous["registration"]==protocol
            state["started"]=previous["started"]
        atomic(path,state)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            hashes={}
            for name,digest in sorted(read(source/"AUDIT.json")["batch_hashes"].items()):
                origin=source/"batches"/name
                assert portable_voc.hash_file(origin)==digest
                fast=read(origin)
                current=out/"batches"/name
                if not current.exists():
                    result,timing=measure(backend,v60.short,bank,fast)
                    atomic(current,dict(ids=fast["ids"],seed=fast["seed"],source=digest,rows=result,seconds=timing))
                observed=read(current)
                assert (observed["ids"],observed["seed"],observed["source"])==(fast["ids"],fast["seed"],digest)
                for qid,row,trial in zip(fast["ids"],fast["rows"],observed["rows"],strict=True):
                    problem=bank[qid]
                    eligible=(row["answer"] or {}).get("finish_reason") not in (None,"length") and bool(roots(problem.question))
                    assert (trial is None) is (not eligible)
                    if trial:
                        state["attempts"]+=1
                        assert 0<trial["generated"]==len(trial["draw"]["token_ids"])<=CAP
                        proof,reason=verify(problem.question,trial["draw"]["text"],trial["draw"]["finish_reason"])
                        assert (proof,reason)==(trial["proof"],trial["reason"])
                        if proof:
                            state["proofs"]+=1
                            assert trial["correct"]==v60.short.score(problem,r"\boxed{"+proof["choice"]+"}")
                hashes[name]=portable_voc.hash_file(current)
                state.update(states=state["states"]+len(observed["ids"]),updated=utc())
                atomic(path,state)
                print(json.dumps({key:state[key] for key in ("states","attempts","proofs")}),flush=True)
            assert state["states"]==state["target"]
            atomic(out/"ACQUISITION.json",dict(registration=protocol,batches=hashes,states=state["states"],
                   attempts=state["attempts"],proofs=state["proofs"],finished=utc()))
            state["status"]="complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"]=utc()
            atomic(path,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
