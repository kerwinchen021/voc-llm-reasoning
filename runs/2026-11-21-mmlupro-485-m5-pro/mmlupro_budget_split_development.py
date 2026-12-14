"""Move output allowance from v60 finalization to native reasoning in matched groups."""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, late_choice
import portable_voc


SPLITS = {"128+320":(128,320),"192+256":(192,256),"256+192":(256,192)}
BATCH_COUNT = 16


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read, parent
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    control=root/"mmlupro-477-route-confirmation"
    prior=root/"mmlupro-477-full-batch-development"
    out=root/"mmlupro-budget-split-development"
    out.mkdir(exist_ok=True)
    ledger_dir=out/"batches"
    ledger_dir.mkdir(exist_ok=True)
    reference=read(control/"AUDIT.json")
    cheap=read(prior/"AUDIT.json")
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    groups=sorted({p.split("-",1)[0] for p in cheap["batch_hashes"] if int(p.split("-",1)[0])<59},
                  key=lambda s:derived_seed(103371,s,"budget-split-group"))[:BATCH_COUNT]
    filenames=sorted(name for name in cheap["batch_hashes"] if name.split("-",1)[0] in groups)
    assert len(filenames)==2*BATCH_COUNT
    manifest=out/"manifest.json"
    frozen={
        "control_audit_sha256":portable_voc.hash_file(control/"AUDIT.json"),
        "short_arm_audit_sha256":portable_voc.hash_file(prior/"AUDIT.json"),
        "code_sha256":portable_voc.hash_file(Path(__file__)),
        "registration":lock,"splits":{k:list(v) for k,v in SPLITS.items()},
        "files":filenames,"hypothesis":"More native reasoning within the existing 448-token combined prefix and answer cap improves accuracy on a matched MMLU-Pro development panel.",
        "scope":"Use 16 complete, label-independent group draws from the audited 477 development questions. Each group preserves the original ordering and both seeds. Original70 and v60 control generations have already been paid. Timings for new variants are physical; across-window wall comparisons are descriptive.",
    }
    if manifest.exists():
        old=read(manifest)
        assert old["protocol"]==frozen
    backend,router,bank=v60.gate.backend_for(REG,plan)
    scorer=load_score_module(Path(plan["scorer_path"]))
    progress=dict(protocol=frozen,status="running",states=0,target=256,errors=0,started=utc())
    atomic(manifest,progress)
    sums=defaultdict(lambda:[0,0,0,0.,0])
    digests={}
    try:
        for name in filenames:
            old_path=control/"batches"/name
            prior_path=prior/"batches"/name
            assert portable_voc.hash_file(old_path)==reference["verified_batches"][name]
            assert portable_voc.hash_file(prior_path)==cheap["batch_hashes"][name]
            old,plain=read(old_path),read(prior_path)
            ids,seed=old["ids"],old["seed"]
            assert (ids,seed)==(plain["ids"],plain["seed"]) and len(ids)==8
            pairs=[(bank[q],seed) for q in ids]
            batch=ledger_dir/name
            if not batch.exists():
                order=list(SPLITS)
                random.Random(derived_seed(seed,name,"budget-split-order")).shuffle(order)
                arms={}
                for variant in order:
                    native,answer=SPLITS[variant]
                    meter=RequestLedger(backend)
                    start=perf_counter()
                    states=v60.checkpoint(meter,pairs,native)
                    continuations=v60.decode(meter,pairs,states,0.,answer,plan["phase"])
                    rows=v60.candidate(meter,router,pairs,states,continuations,plan["locked_v60_arm"])
                    before=[row["correct"] for row in rows]
                    extra_input,extra_output=late_choice(backend,v60.short,pairs,states,rows,scorer)
                    wall=perf_counter()-start
                    for row,raw in zip(rows,before,strict=True):
                        row["v60_before_readout_correct"]=raw
                    assert meter.generated+extra_output==sum(row["output_tokens"] for row in rows)
                    arms[variant]=dict(rows=rows,submitted=meter.submitted+extra_input,
                                       generated=meter.generated+extra_output,wall=wall)
                atomic(batch,dict(ids=ids,seed=seed,order=order,arms=arms,
                                   source_batch=reference["verified_batches"][name]))
            block=read(batch)
            assert (block["ids"],block["seed"],block["source_batch"])==(ids,seed,reference["verified_batches"][name])
            digests[name]=portable_voc.hash_file(batch)
            for arm, data in {"original70":old["arms"]["original70"],"64+384":plain,**block["arms"]}.items():
                hit=0
                for q,row in zip(ids,data["rows"],strict=True):
                    assert (row["problem_id"],row["seed"])==(q,seed)
                    correct=parent.regrade(row,bank[q])[0] if arm=="original70" else int(v60.short.score(bank[q],row["accepted"]))
                    assert correct==row["correct"] and row["output_tokens"]==sum(row["ledger"].values())
                    hit+=correct
                used=sums[seed,arm]
                values=[hit,data["generated"],data["submitted"],data["wall"],len(ids)]
                for i,x in enumerate(values):
                    used[i]+=x
            progress["states"]+=len(ids)
            atomic(manifest,progress)
            print(json.dumps({"states":progress["states"],"target":progress["target"]}),flush=True)
        assert progress["states"]==progress["target"]
        progress["status"]="complete"
    except BaseException as error:
        progress.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        progress["updated"]=utc()
        atomic(manifest,progress)

    result=defaultdict(dict)
    for (seed,arm),(hit,generated,submitted,time,n) in sums.items():
        assert n==128
        orig,orig_gen,_,_,_=sums[seed,"original70"]
        short=sums[seed,"64+384"][0]
        result[arm][seed]=dict(n=n,correct=hit,delta_to_original70_pp=100*(hit-orig)/n,
                               delta_to_v60_pp=100*(hit-short)/n,
                               generated_saving_pct=100*(1-generated/orig_gen),generated=generated/n,
                               total=(submitted+generated)/n, measured_component_seconds=time/n)
    atomic(out/"AUDIT.json",dict(by_arm_seed=result,batches=digests,scope=frozen["scope"]))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

