"""Measure independent numerical drafts with answer choices withheld until readout."""

from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import proposal
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG, options
import portable_voc


CAPS=(112,224)
JOB="mmlupro-blind-restart-v1"
PROMPT=("Solve the numerical problem independently. Use the shortest complete calculation. "
        "Check the requested quantity and units. Put just the numerical result in "+r"\boxed{}"+".")


def measure(backend,short,scorer,bank,batch,selected=None):
    from voc_baseline.inference import derived_seed

    slots,requests=[],[]
    settings=replace(backend.sampling,temperature=0.)
    ids,seed=batch["ids"],batch["seed"]
    if selected is None:
        selected = [(row["answer"] or {}).get("finish_reason") not in (None,"length") for row in batch["rows"]]
    for i,(qid,issue) in enumerate(zip(ids,selected,strict=True)):
        if not issue:
            continue
        problem=bank[qid]
        source=stem(problem.question)
        assert source!=problem.question
        prompt=backend.prepare_control(source+"\n\n"+PROMPT)
        requests.append((prompt,max(CAPS),derived_seed(seed,qid,JOB),settings))
        slots.append((i,problem,options(problem.question)))
    clock=perf_counter()
    physical=backend.generate_to_box(requests)
    timing={"full_decode":perf_counter()-clock}
    output=[None]*len(ids)
    plans={cap:[] for cap in CAPS}
    for (idx,problem,offered),request,draw in zip(slots,requests,physical,strict=True):
        output[idx]=dict(prompt_tokens=len(request[0]),draw=asdict(draw),profiles={})
        direct=proposal(short.complete_box(draw.text) or "",offered)
        for cap in CAPS:
            token_ids=draw.token_ids[:cap]
            inside=direct if len(draw.token_ids)<=cap else None
            track=dict(direct_choice=inside,generated=len(token_ids),submitted=len(request[0]),
                      correct=int(short.score(problem,r"\boxed{"+inside+"}")) if inside else None)
            output[idx]["profiles"][str(cap)]=track
            if inside is not None:
                continue
            if draw.finish_reason=="eos" and len(draw.token_ids)<=cap:
                token_ids=token_ids[:-1]
            menu=", ".join(offered)
            cue="\n\nThe numerical choices are "+menu+". Select the value best supported by the calculation. Final answer: "+r"\boxed{"
            context=request[0]+token_ids+backend.encode(cue)
            encoded=[backend.encode(value+"}") for value in offered]
            plans[cap].append((track,problem,(context,encoded,offered,0)))
    for cap,queued in plans.items():
        clock=perf_counter()
        measurements=scorer(backend,[case for _,_,case in queued])
        timing[f"readout_{cap}"]=perf_counter()-clock
        for (row,problem,case),(value,margin,generated) in zip(queued,measurements,strict=True):
            context,encoded,_,_=case
            row["readout"]=dict(choice=value,margin=margin,generated=generated,
                submitted=len(context)+len(encoded)*(max(map(len,encoded))-1),
                correct=int(short.score(problem,r"\boxed{"+value+"}")))
    return output,timing


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    source=root/"mmlupro-477-full-batch-development"
    output=root/"mmlupro-blind-restart-development"
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest=output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=portable_voc.hash_file(REG)
        plan=portable_voc.verify_inputs(REG,seal)
        protocol=dict(registration=seal,runner=portable_voc.hash_file(Path(__file__)),model=portable_voc.MODEL_SHA,
            q=portable_voc.Q_SHA,caps=list(CAPS),source=portable_voc.hash_file(source/"AUDIT.json"),
            scorer=portable_voc.hash_file(Path(plan["scorer_path"])))
        status=dict(registration=protocol,states=0,target=954,attempts=0,status="running",errors=0,started=utc())
        if manifest.exists():
            old=read(manifest)
            assert old["registration"]==protocol
            status["started"]=old["started"]
        atomic(manifest,status)
        try:
            backend,q,bank=v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            scorer=load_score_module(Path(plan["scorer_path"]))
            files={}
            for name,checksum in sorted(read(source/"AUDIT.json")["batch_hashes"].items()):
                path=source/"batches"/name
                assert portable_voc.hash_file(path)==checksum
                batch=read(path)
                ids,seed=batch["ids"],batch["seed"]
                target=output/"batches"/name
                if not target.exists():
                    rows,timing=measure(backend,v60.short,scorer,bank,batch)
                    atomic(target,dict(ids=ids,seed=seed,source=checksum,rows=rows,timing=timing))
                saved=read(target)
                assert (saved["ids"],saved["seed"],saved["source"])==(ids,seed,checksum)
                for qid,base,row in zip(ids,batch["rows"],saved["rows"],strict=True):
                    assert (row is not None)==((base["answer"] or {}).get("finish_reason") not in (None,"length"))
                    if row is None:
                        continue
                    status["attempts"]+=1
                    assert 0<len(row["draw"]["token_ids"])<=max(CAPS)
                    for cap,profile in row["profiles"].items():
                        assert profile["generated"]==min(int(cap),len(row["draw"]["token_ids"]))
                        assert profile["submitted"]==row["prompt_tokens"]
                        answer=profile if profile["direct_choice"] else profile["readout"]
                        value=answer.get("direct_choice") or answer["choice"]
                        assert answer["correct"]==v60.short.score(bank[qid],r"\boxed{"+value+"}")
                files[name]=portable_voc.hash_file(target)
                status.update(states=status["states"]+len(ids),updated=utc())
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","attempts","errors")}),flush=True)
            assert status["states"]==status["target"]
            atomic(output/"ACQUISITION.json",dict(registration=protocol,batches=files,states=status["states"],
                   attempts=status["attempts"],finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__=="__main__":
    run(Path(sys.argv[1]))
