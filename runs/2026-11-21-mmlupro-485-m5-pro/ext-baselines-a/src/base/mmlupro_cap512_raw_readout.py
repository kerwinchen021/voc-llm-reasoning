"""Measure option readout from the cap-512 draft before any recovery is requested."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_live_gate import NAME as ONLINE, choose_values
from mmlupro_cap512_long_resume_routing import load_panel_with_long_resume
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_route_confirmation import REG, options
import portable_voc


NAME = "mmlupro-cap512-raw-readout-development"
ACTIONS = ("raw_readout_0","raw_guarded_readout_0")
CUE = "\n\nChoose the listed numerical value most supported by the work above. Final answer: " + r"\boxed{"


def measure(backend, v60, scorer, bank, rows):
    from voc_controller.state import State

    started = perf_counter()
    prompts, result, slots = [], [None]*len(rows), []
    for i,row in enumerate(rows):
        answer = row.get("answer") or {}
        if answer.get("finish_reason") != "length":
            continue
        state = State.from_dict(row["state"])
        context = v60.short.complete_state_input(backend,state)
        prompts.append((context+answer["token_ids"]+backend.encode(CUE),options(bank[row["id"]].question)))
        slots.append((i,len(state.prompt)+len(context),len(state.reasoning)+len(answer["token_ids"])))
    choose = choose_values(backend,scorer,prompts)
    elapsed = perf_counter()-started
    for (i,base_in,base_out),readout in zip(slots,choose,strict=True):
        problem = bank[rows[i]["id"]]
        value = r"\boxed{"+readout["value"]+"}"
        result[i] = dict(readout,base_in=base_in,base_out=base_out,correct=int(v60.short.score(problem,value)))
    return result,elapsed


def load_raw_panel(root, captured):
    from stochastic_voc.mmlupro_numeric_control_online import read

    _,sources,batches,keys,labels,values,*_ = load_panel_with_long_resume(root)
    design,raw,ledger,allowed,original,folds,seeds = values
    n = len(labels)
    index = {key:i for i,key in enumerate(keys)}
    direct = np.repeat(ledger[:,:1],len(ACTIONS),axis=1)
    eligible = np.zeros(len(keys),dtype=bool)
    effects = defaultdict(Counter)
    folder = root/NAME
    assert batches == len(captured["batches"])
    for name,digest in captured["batches"].items():
        path = folder/"batches"/name
        assert portable_voc.hash_file(path) == digest
        batch = read(path)
        seed = batch["seed"]
        for qid,r in zip(batch["ids"],batch["rows"],strict=True):
            i = index[qid,seed]
            assert (r is not None) == bool(allowed[i,1])
            if r is None:
                continue
            assert not eligible[i]
            eligible[i] = True
            new = (r["correct"],r["base_out"]+r["generated"],r["base_in"]+r["submitted"])
            old = ledger[i,0]
            direct[i,0] = new
            direct[i,1] = new if r["margin"]>=READOUT_MARGIN else (
                old[0],old[1]+r["generated"],old[2]+r["submitted"])
            effects[seed].update(eligible=1,improves=int(new[0]>old[0]),regresses=int(new[0]<old[0]),
                                 generated_delta=int(new[1]-old[1]),submitted_delta=int(new[2]-old[2]))
    assert np.array_equal(eligible,allowed[:,1]) and eligible.sum() == 151
    combined = np.concatenate((ledger[:,:n],direct,ledger[:,n:]),axis=1)
    legal = np.column_stack((allowed[:,:n],eligible,eligible,allowed[:,n:]))
    asset = folder/"ACQUISITION.json"
    sources[str(asset.relative_to(root))] = portable_voc.hash_file(asset)
    return sources,batches,keys,(*labels,*ACTIONS),(design,raw,combined,legal,original,folds,seeds),effects


def analyze(root, captured):
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,batches,keys,labels,values,effects = load_raw_panel(root,captured)
    design,raw,ledger,allowed,original,folds,seeds = values
    actions = (*labels,*INDEPENDENT)
    cohort = REG.with_name("cohort477.jsonl")
    capped,_ = add_categories(raw,keys,cohort)
    uncapped,_ = add_categories(design,keys,cohort)
    risk = separate_risks(ledger[:,0,0],True)
    result = evaluate(design,capped,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(uncapped,ledger,allowed),restart_predictor=risk,restart_penalties=PENALTIES,
        actions=actions,continuation_labels=labels)
    atomic(root/NAME/"AUDIT.json",dict(states=len(keys),batches=batches,sources=sources,acquisition=captured,
        effects=effects,result=result,scope="Development only. Use a readout over the already paid raw "
        "512-token capped draft. An accepted readout may bypass recovery. A guarded rejected readout "
        "charges its own costs, then retains and charges the old recovery. The continuation action menu "
        "shares risk slopes. Held batch groups keep both seeds together. Timing is readout component only."))
    return result


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    source,target = root/FRONTIER,root/NAME
    (target/"batches").mkdir(parents=True,exist_ok=True)
    record = target/"manifest.json"
    plan_hash = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,plan_hash)
    sweep_path = source/"AUDIT.json"
    sweep = read(sweep_path)
    assert sweep["registration"]["registration"] == plan_hash
    assert (sweep["registration"]["model"],sweep["registration"]["q"]) == (portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    protocol = dict(plan=plan_hash,source=portable_voc.hash_file(sweep_path),model=portable_voc.MODEL_SHA,
        q=portable_voc.Q_SHA,runner=portable_voc.hash_file(Path(__file__)),
        scorer=portable_voc.hash_file(Path(plan["scorer_path"])),margin=READOUT_MARGIN,cue=CUE)
    with (target/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = dict(status="queued",states=0,target=954,readouts=0,errors=0,registration=protocol,updated=utc())
        if record.exists():
            assert read(record)["registration"] == protocol
        atomic(record,status)
        try:
            online = root/ONLINE
            with (online/"worker.lock").open("a") as predecessor:
                fcntl.flock(predecessor,fcntl.LOCK_EX)
                old = read(online/"manifest.json")
                assert (old["status"],old["states"],old["errors"]) == ("complete",954,0)
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            status.update(status="running",updated=utc())
            atomic(record,status)
            timing,hashes = Counter(),{}
            for name,digest in sorted(sweep["batches"].items()):
                path = source/"batches"/name
                assert portable_voc.hash_file(path) == digest
                batch = read(path)
                rows = batch["arms"]["512"]["rows"]
                output = target/"batches"/name
                ids,seed = batch["ids"],batch["seed"]
                if not output.exists():
                    results,elapsed = measure(backend,v60,scorer,bank,rows)
                    atomic(output,dict(ids=ids,seed=seed,source=digest,rows=results,seconds=elapsed))
                result = read(output)
                assert (result["ids"],result["seed"],result["source"]) == (ids,seed,digest)
                timing[seed] += result["seconds"]
                hashes[name] = portable_voc.hash_file(output)
                status.update(states=status["states"]+len(ids),updated=utc(),
                    readouts=status["readouts"]+sum(row is not None for row in result["rows"]))
                atomic(record,status)
            assert (status["states"],status["readouts"],len(hashes)) == (954,151,120)
            captured = dict(registration=protocol,batches=hashes,seconds_by_seed=timing,
                            states=954,measured_readouts=151,finished=utc())
            atomic(target/"ACQUISITION.json",captured)
            status["status"]="complete"
            result = analyze(root,captured)
            print(json.dumps({seed:[r["correct"],r["generated_saving_pct"],r["total_saving_pct"]]
                              for seed,r in result["residual_correction"].items()},indent=2),flush=True)
        except BaseException as err:
            status.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            status["updated"] = utc()
            atomic(record,status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
