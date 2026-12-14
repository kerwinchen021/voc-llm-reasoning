"""Run the sealed held-fold policies with an actual request ledger on exposed development."""

from collections import Counter, defaultdict
from dataclasses import replace
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_blind_restart import JOB as BLIND_PHASE, PROMPT as BLIND_PROMPT, stem
from mmlupro_bounded_correction import correction, proposal
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_frozen_gate import NAME as FROZEN, predict
from mmlupro_cap512_native_retry import NAME as PRIOR
from mmlupro_draft_actions import make_requests
from mmlupro_route_confirmation import REG, late_choice, options
from voc_baseline.inference import derived_seed
import portable_voc


NAME = "mmlupro-cap512-live-gate-development"
BOX = r"\boxed{"
RESUME_CUE = "\n\nSelect the numerical choice justified by the calculation. Final answer: " + BOX


def choose_values(backend, scorer, requests):
    cases = []
    for context, offered in requests:
        encoded = [backend.encode(value+"}") for value in offered]
        cases.append((context,encoded,offered,0))
    return [dict(value=value,margin=margin,generated=generated,
                 submitted=len(context)+len(encoded)*(max(map(len,encoded))-1))
            for (context,encoded,_,_),(value,margin,generated) in zip(
                cases,scorer(backend,cases),strict=True)] if cases else []


def resume(backend, short, scorer, pairs, rows, selected):
    """Return the chosen scalar when the selected continuation accepts one."""
    requests, slots = make_requests(backend,short,pairs,rows,"resume")
    requests = [(context,int(selected[i].rsplit("_",1)[1]),seed,sampling)
                for (context,_,seed,sampling),(i,_,_) in zip(requests,slots,strict=True)]
    chosen, readouts = {}, []
    for (i,_,offered),request,draw in zip(slots,requests,backend.generate_to_box(requests),strict=True):
        prior = rows[i]["answer"]["token_ids"]
        joined = backend.tokenizer.decode(prior+draw.token_ids,skip_special_tokens=True)
        value = proposal(short.complete_box(joined) or "",offered)
        if value is not None:
            chosen[i] = value
        elif "readout" in selected[i]:
            tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
            readouts.append((i,request[0]+tail+backend.encode(RESUME_CUE),offered))
    scores = choose_values(backend,scorer,[(context,offered) for _,context,offered in readouts])
    for (i,_,_), receipt in zip(readouts,scores,strict=True):
        if "guarded" not in selected[i] or receipt["margin"] >= READOUT_MARGIN:
            chosen[i] = receipt["value"]
    return chosen,sum(x["submitted"] for x in scores),sum(x["generated"] for x in scores)


def blind_retry(backend, short, scorer, pairs):
    """Run only the chosen 224-token profile and its conditional readout."""
    sampling = replace(backend.sampling,temperature=0.)
    requests = [(backend.prepare_control(stem(problem.question)+"\n\n"+BLIND_PROMPT),
                 224,derived_seed(seed,problem.id,BLIND_PHASE),sampling) for problem,seed in pairs]
    chosen, readouts = {}, []
    for i,((problem,_),request,draw) in enumerate(zip(pairs,requests,backend.generate_to_box(requests),strict=True)):
        offered = options(problem.question)
        value = proposal(short.complete_box(draw.text) or "",offered)
        if value is not None:
            chosen[i] = value
            continue
        tail = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
        cue = "\n\nThe numerical choices are "+", ".join(offered)+". Select the value best supported by the calculation. Final answer: "+BOX
        readouts.append((i,request[0]+tail+backend.encode(cue),offered))
    scores = choose_values(backend,scorer,[(context,offered) for _,context,offered in readouts])
    for (i,_,_), receipt in zip(readouts,scores,strict=True):
        chosen[i] = receipt["value"]
    return chosen,sum(x["submitted"] for x in scores),sum(x["generated"] for x in scores)


def collect(backend, q, v60, plan, scorer, pairs, subjects, weights, fold):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    start = perf_counter()
    states = v60.checkpoint(meter,pairs,64)
    answers = v60.decode(meter,pairs,states,0.,512,plan["phase"])
    checkpoint = weights["folds"][str(fold)]
    categories = weights["categories"]
    actions = ["fixed_512"]*len(pairs)
    output = [None]*len(pairs)
    capped = {i for i,a in enumerate(answers) if a and a["finish_reason"] == "length"}
    eligible = []
    for i, answer in enumerate(answers):
        if i in capped:
            actions[i] = predict(checkpoint,categories,subjects[i],{"answer":answer},
                                 checkpoint["continuation"]["actions"])
            if actions[i] != "fixed_512":
                eligible.append(i)
    extra_in, extra_out = 0,0
    raw = [i for i in eligible if actions[i].startswith("raw_")]
    readouts = {}
    if raw:
        from mmlupro_cap512_raw_readout import CUE

        suffix = meter.encode(CUE)
        requests = [(v60.short.complete_state_input(meter,states[i])+answers[i]["token_ids"]+suffix,
                     options(pairs[i][0].question)) for i in raw]
        scores = choose_values(meter,scorer,requests)
        for i,receipt in zip(raw,scores,strict=True):
            extra_in += receipt["submitted"]
            extra_out += receipt["generated"]
            adopted = "guarded" not in actions[i] or receipt["margin"]>=READOUT_MARGIN
            readouts[i] = dict(receipt,adopted=adopted)
            if adopted:
                output[i] = BOX+receipt["value"]+"}"
    resumed = [i for i in eligible if not actions[i].startswith("raw_")]
    subset = [(i,pairs[i],{"answer":answers[i],"state":states[i].to_dict()}) for i in resumed]
    if subset:
        chosen,add_in,add_out = resume(meter,v60.short,scorer,[pair for _,pair,_ in subset],
            [row for _,_,row in subset],[actions[i] for i,_,_ in subset])
        extra_in += add_in
        extra_out += add_out
        for idx,value in chosen.items():
            output[resumed[idx]] = BOX+value+"}"

    fallback = [i for i,value in enumerate(output) if value is None]
    group = [pairs[i] for i in fallback]
    group_states = [states[i] for i in fallback]
    if group:
        finalized = v60.candidate(meter,q,group,group_states,[answers[i] for i in fallback],plan["locked_v60_arm"])
        add_in,add_out = late_choice(meter,v60.short,group,group_states,finalized,scorer)
        extra_in += add_in
        extra_out += add_out
    else:
        finalized = []
    by_action = defaultdict(list)
    for i,row in zip(fallback,finalized,strict=True):
        output[i] = row["accepted"]
        if i not in capped and answers[i] is not None:
            actions[i] = predict(checkpoint,categories,subjects[i],row,checkpoint["restart"]["actions"])
            by_action[actions[i]].append((i,row))

    if short_jobs := by_action.get("restart_short"):
        prior_in,prior_out = meter.submitted,meter.generated
        trial,_ = correction(meter,v60.short,scorer,[pairs[i][0] for i,_ in short_jobs],
                             [row for _,row in short_jobs],"restart_short",pairs[0][1])
        # The correction helper includes readout in its costs, but the request meter counts its decode already.
        extra_in += sum(row["submitted"] for row in trial) - (meter.submitted-prior_in)
        extra_out += sum(row["generated"] for row in trial) - (meter.generated-prior_out)
        for (i,_), row in zip(short_jobs,trial,strict=True):
            output[i] = BOX+row["choice"]+"}"
    if blind_jobs := by_action.get("blind_readout_224"):
        choose,add_in,add_out = blind_retry(meter,v60.short,scorer,[pairs[i] for i,_ in blind_jobs])
        extra_in += add_in
        extra_out += add_out
        for idx,value in choose.items():
            output[blind_jobs[idx][0]] = BOX+value+"}"
    seconds = perf_counter()-start
    rows = [dict(id=problem.id,seed=seed,action=action,answer=text,correct=int(v60.short.score(problem,text)))
            for (problem,seed),action,text in zip(pairs,actions,output,strict=True)]
    for i,receipt in readouts.items():
        rows[i]["raw_readout"] = receipt
    return dict(rows=rows,generated=meter.generated+extra_out,submitted=meter.submitted+extra_in,
                decode_requests=meter.calls,seconds=seconds)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    old = root/PRIOR
    with (old/"worker.lock").open("a") as previous:
        fcntl.flock(previous,fcntl.LOCK_EX)
        prior = read(old/"manifest.json")
        assert (prior["status"],prior["states"],prior["decode_calls"],prior["errors"]) == ("complete",954,803,0)

    folder = root/NAME
    (folder/"batches").mkdir(parents=True,exist_ok=True)
    source, frontier = root/FROZEN, root/FRONTIER
    weight_path, decisions_path = source/"HELD_FOLD_WEIGHTS.json", source/"DEVELOPMENT_DECISIONS.jsonl"
    source_audit, panel = read(source/"AUDIT.json"), read(frontier/"AUDIT.json")
    assert portable_voc.hash_file(weight_path) == source_audit["frozen_weights_sha256"]
    assert portable_voc.hash_file(decisions_path) == source_audit["decisions_sha256"]
    weights = read(weight_path)
    expected = {(row["id"],row["seed"]):row for row in map(json.loads,decisions_path.read_text().splitlines())}
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    cohort = REG.with_name("cohort477.jsonl")
    assert weights["cohort_sha256"] == portable_voc.hash_file(cohort)
    assert (weights["model"],weights["q"],panel["registration"]["registration"]) == (portable_voc.MODEL_SHA,portable_voc.Q_SHA,seal)
    subjects = {row["id"]:dict(question=row["question"],category=row["category"],
                              author_format=row.get("author_format","scalar_choice"))
                for row in map(json.loads,cohort.read_text().splitlines())}
    manifest = folder/"manifest.json"
    protocol = dict(registration=seal,model=weights["model"],q=weights["q"],weights=source_audit["frozen_weights_sha256"],
                    fixture=source_audit["decisions_sha256"],runner=portable_voc.hash_file(Path(__file__)))
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if manifest.exists():
            assert read(manifest)["registration"] == protocol
        status = dict(status="running",states=0,target=954,errors=0,registration=protocol,updated=utc())
        atomic(manifest,status)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(subjects) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(8)])
            hashes, per_seed = {}, defaultdict(Counter)
            for name,digest in sorted(panel["batches"].items()):
                physical = frontier/"batches"/name
                assert portable_voc.hash_file(physical) == digest
                batch = read(physical)
                ids,seed = batch["ids"],batch["seed"]
                fold = sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
                destination = folder/"batches"/name
                if not destination.exists():
                    actual = collect(backend,q,v60,plan,scorer,[(bank[key],seed) for key in ids],
                                     [subjects[key] for key in ids],weights,fold)
                    atomic(destination,dict(ids=ids,seed=seed,fold=fold,reference=digest,**actual))
                actual = read(destination)
                assert (actual["ids"],actual["seed"],actual["fold"],actual["reference"]) == (ids,seed,fold,digest)
                fixture = [expected[key,seed] for key in ids]
                for key, row, ref in zip(ids,actual["rows"],fixture,strict=True):
                    assert (row["id"],row["seed"],ref["fold"]) == (key,seed,fold)
                    assert v60.short.score(bank[key],row["answer"]) == row["correct"]
                action_mismatch = sum(a["action"] != b["action"] for a,b in zip(actual["rows"],fixture,strict=True))
                per_seed[seed].update(n=len(ids),correct=sum(r["correct"] for r in actual["rows"]),
                    generated=actual["generated"],submitted=actual["submitted"],seconds=actual["seconds"],
                    decode_requests=actual["decode_requests"],action_mismatches=action_mismatch,
                    generated_minus_replay=actual["generated"]-sum(r["generated"] for r in fixture),
                    submitted_minus_replay=actual["submitted"]-sum(r["submitted"] for r in fixture))
                hashes[name] = portable_voc.hash_file(destination)
                status.update(states=status["states"]+len(ids),updated=utc(),by_seed=per_seed)
                atomic(manifest,status)
                print(json.dumps(dict(states=status["states"],target=954,last_batch_seconds=actual["seconds"])),flush=True)
            assert status["states"] == len(expected) == 954 and len(hashes) == 120
            comparison = {}
            for seed,row in per_seed.items():
                fixed = panel["by_seed"][str(seed)]["Fixed v60/512"]
                original = panel["by_seed"][str(seed)]["Original70"]
                n = row["n"]
                comparison[seed] = dict(delta_pp=100*(row["correct"]-original["correct"])/n,
                    generation_saving_pct=100*(1-row["generated"]/n/original["generated_per_question"]),
                    total_saving_pct=100*(1-(row["generated"]+row["submitted"])/n/original["total_per_question"]),
                    seconds_per_question=row["seconds"]/n,
                    archived_original70_seconds_per_question=original["seconds_per_question"],
                    archived_fixed512_seconds_per_question=fixed["seconds_per_question"])
            atomic(folder/"AUDIT.json",dict(registration=protocol,states=954,batches=hashes,by_seed=per_seed,
                comparison=comparison,
                finished=utc(),scope="Physical online held-fold development. Timing includes adaptive generation, "
                "policy inference and readout within every batch. Model loading, warmup, archival I/O and final "
                "evaluation scoring are separate. Original70 and fixed 512 timing are archived from separate "
                "physical measurement windows. A reproducibility check on exposed data."))
            status["status"] = "complete"
        except BaseException as err:
            status.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            status["updated"] = utc()
            atomic(manifest,status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
