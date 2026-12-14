"""Compare a terminal decoder adapter in matched batches using the frozen native model."""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, late_choice
import portable_voc


def candidate(backend, model, router, pairs, states, v60, plan, scorer):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    start = perf_counter()
    base_model = backend.model
    try:
        backend.model = model
        answers = v60.decode(meter, pairs, states, 0., v60.FIRST_CAP, plan["phase"])
    finally:
        backend.model = base_model
    rows = v60.candidate(meter, router, pairs, states, answers, plan["locked_v60_arm"])
    inputs, outputs = late_choice(backend, v60.short, pairs, states, rows, scorer)
    native_outputs = sum(len(state.reasoning) for state in states)
    assert meter.generated + outputs + native_outputs == sum(row["output_tokens"] for row in rows)
    return dict(rows=rows, generated=meter.generated + outputs, submitted=meter.submitted + inputs,
                phase_seconds=perf_counter()-start)


def run(root, mode):
    import mlx.core as mx
    from mlx_lm.utils import load
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent, read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    sft = root/"mmlupro-short-finalizer-adapter-development"
    preference=root/"mmlupro-short-finalizer-preference-development"
    trained_comparator=None
    if mode=="preference":
        training=preference
        trained_comparator=sft
        comparator_name,candidate_name="sft_short","preference_short"
        checkpoint="Use the fixed preference-training endpoint and the preceding 160-step adapter as control."
    elif mode=="hard":
        training=root/"mmlupro-short-finalizer-hard-development"
        trained_comparator=preference
        comparator_name,candidate_name="preference_short","hard_short"
        checkpoint="Use the fixed hard-example endpoint and its preceding preference adapter as control."
    elif mode=="sft":
        training=sft
        comparator_name,candidate_name="base_short","adapter_short"
        checkpoint="Use the final 160-step supervised checkpoint and the unadapted base as control."
    else:
        raise ValueError(f"Unknown adaptation mode: {mode}")
    train = read(training/"TRAINING_AUDIT.json")
    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG, lock)
    assert train["base_model_sha256"] == portable_voc.MODEL_SHA
    assert portable_voc.hash_file(training/"adapter"/"adapters.safetensors") == train["final_adapter_sha256"]
    reference = root/"mmlupro-477-route-confirmation"
    original = read(reference/"AUDIT.json")
    used = read(root/"mmlupro-budget-split-development"/"AUDIT.json")["batches"]
    all_names = original["verified_batches"]
    batches = {name.split("-",1)[0] for name in all_names if int(name.split("-",1)[0])<59}
    eligible = batches - {name.split("-",1)[0] for name in used}
    groups = sorted(eligible,key=lambda k:derived_seed(103601,k,"adapter-development-batch"))[:16]
    sample = sorted(name for name in all_names if name.split("-",1)[0] in groups)
    assert len(sample)==32
    out = training/"paired_probe"
    (out/"batches").mkdir(parents=True,exist_ok=True)
    manifest = out/"manifest.json"
    settings = {
        "mode":mode,
        "training": portable_voc.hash_file(training/"TRAINING_AUDIT.json"),
        "reference": portable_voc.hash_file(reference/"AUDIT.json"), "registration": lock,
        "runner":portable_voc.hash_file(Path(__file__)), "batches":sample,
        "rules":checkpoint+" The two arms have the same 64-token native state "
                "and identical v60 rules. The adapted weights run only for the first conditional answer, "
                "while later repairs, restarts and numeric scores use the frozen base.",
        "scope":"128 development questions from complete MMLU-Pro batches outside the earlier 128-question "
                "budget pilot. Questions appear in neither the adapter train nor its validation splits. "
                "Run the two short v60 arms in randomized order in the same window. Original70 is the archived "
                "full-group control with matching seed and questions. Charge the shared native cost separately "
                "to each policy. No reserved 847-question inference.",
    }
    if manifest.exists():
        assert read(manifest)["registration"]==settings
    progress=dict(registration=settings,status="running",states=0,target=256,errors=0,started=utc())
    atomic(manifest,progress)
    tallies=defaultdict(list)
    hashes={}
    try:
        backend, router, bank = v60.gate.backend_for(REG, plan)
        base = backend.model
        adapted,_ = load(str(portable_voc.MODEL.parent), adapter_path=str(training/"adapter"))
        adapted.set_dtype(mx.float16)
        mx.eval(adapted.parameters())
        comparator=base
        if trained_comparator:
            adapter_dir=trained_comparator/"adapter"
            assert portable_voc.hash_file(adapter_dir/"adapters.safetensors")==train["initial_adapter_sha256"]
            comparator,_=load(str(portable_voc.MODEL.parent),adapter_path=str(adapter_dir))
            comparator.set_dtype(mx.float16)
            mx.eval(comparator.parameters())
        scorer = load_score_module(Path(plan["scorer_path"]))
        for name in sample:
            origin=reference/"batches"/name
            verified=all_names[name]
            assert portable_voc.hash_file(origin)==verified
            old=read(origin)
            ids,seed=old["ids"],old["seed"]
            assert len(ids)==8
            path=out/"batches"/name
            if not path.exists():
                pairs=[(bank[q],seed) for q in ids]
                common=RequestLedger(backend)
                start=perf_counter()
                states=v60.checkpoint(common,pairs,64)
                native_seconds=perf_counter()-start
                order=[comparator_name,candidate_name]
                random.Random(derived_seed(seed,name,"short-adapter-order")).shuffle(order)
                models={comparator_name:comparator,candidate_name:adapted}
                arms={}
                for arm in order:
                    stage=candidate(backend,models[arm],router,pairs,states,v60,plan,scorer)
                    stage["generated"]+=common.generated
                    stage["submitted"]+=common.submitted
                    stage["wall"]=native_seconds+stage["phase_seconds"]
                    arms[arm]=stage
                atomic(path,dict(ids=ids,seed=seed,arms=arms,order=order,source_batch=verified))
            block=read(path)
            assert (block["ids"],block["seed"],block["source_batch"])==(ids,seed,verified)
            hashes[name]=portable_voc.hash_file(path)
            for arm,data in {"original70":old["arms"]["original70"],**block["arms"]}.items():
                hits=[]
                for q,row in zip(ids,data["rows"],strict=True):
                    assert (row["problem_id"],row["seed"])==(q,seed)
                    hit = (parent.regrade(row,bank[q])[0] if arm=="original70" else
                           v60.short.score(bank[q],row["accepted"]))
                    assert hit==row["correct"] and row["output_tokens"]==sum(row["ledger"].values())
                    hits.append(hit)
                assert data["generated"]==sum(row["output_tokens"] for row in data["rows"])
                tallies[seed,arm].append((sum(hits),data["generated"],data["submitted"],data["wall"]))
            progress.update(states=progress["states"]+8,updated=utc())
            atomic(manifest,progress)
            print(json.dumps({"states":progress["states"],"target":progress["target"]}),flush=True)
        assert progress["states"]==256
        findings={}
        for seed in SEEDS:
            old=np.array(tallies[seed,"original70"])
            base_short=np.array(tallies[seed,comparator_name])
            n=8*len(old)
            draws=np.random.default_rng(103609).integers(len(old),size=(10000,len(old)))
            totals=old.sum(axis=0)
            result={}
            for arm in ("original70",comparator_name,candidate_name):
                current=np.array(tallies[seed,arm])
                value=current.sum(axis=0)
                delta=100*(value[0]-totals[0])/n
                saving=100*(1-value[1]/totals[1])
                paired=(current[draws,0]-old[draws,0]).sum(axis=1)*100/n
                result[arm]=dict(
                    n=n,correct=int(value[0]),accuracy_pct=100*value[0]/n,delta_pp=delta,
                    delta_to_comparator_pp=100*(value[0]-base_short[:,0].sum())/n,
                    bootstrap_ci95_pp=np.quantile(paired,[.025,.975]).tolist(),
                    generated_per_question=value[1]/n,generated_saving_pct=saving,
                    total_per_question=sum(value[1:3])/n,total_saving_pct=100*(1-sum(value[1:3])/sum(totals[1:3])),
                    measured_seconds_per_question=value[3]/n,meets_primary=bool(delta>=.10 and saving>=50),
                )
            findings[seed]=result
        atomic(out/"AUDIT.json",dict(by_seed=findings,batches=hashes,scope=settings["scope"]))
        progress["status"]="complete"
        print(json.dumps(findings,indent=2))
    except BaseException as error:
        progress.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        progress["updated"]=utc()
        atomic(manifest,progress)


if __name__=="__main__":
    path=Path(sys.argv[1])
    run(path,sys.argv[2] if len(sys.argv)>2 else "sft")
