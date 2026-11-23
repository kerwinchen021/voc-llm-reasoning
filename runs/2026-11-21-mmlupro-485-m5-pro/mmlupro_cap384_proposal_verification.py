"""Measure short recalculation given the paid numerical readout of a capped draft."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import CAP, proposal
from mmlupro_cap384_raw_readout import NAME as RAW384
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_live_gate import choose_values
from mmlupro_cap_action_budget_floor import compare
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_mixed_action_headroom import ACTIONS, data_477
from mmlupro_route_confirmation import BATCH, REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-proposal-verification-development"
ARMS = ("verify_384_proposal", "verify_384_proposal_guarded")
CUE = "\n\nSelect the numerical choice justified by the calculation. Final answer: " + r"\boxed{"


def question_with_proposal(problem, value):
    return (stem(problem.question) + f"\n\nAn earlier draft proposed {value}. "
        "Recalculate the quantity from the question. Give one short calculation with units "
        "and put the resulting number in " + r"\boxed{}" + ".")


def measure(backend, short, scorer, bank, ids, seed, paid):
    from voc_baseline.inference import derived_seed

    settings = replace(backend.sampling, temperature=0.)
    rows = [None] * len(ids)
    requested, slots = [], []
    for i, (qid, receipt) in enumerate(zip(ids, paid, strict=True)):
        if receipt is None:
            continue
        p = bank[qid]
        offered = options(p.question)
        assert receipt["value"] in offered
        prompt = backend.prepare_control(question_with_proposal(p, receipt["value"]))
        requested.append((prompt, CAP, derived_seed(seed, qid, NAME), settings))
        slots.append((i, offered))
    started = perf_counter()
    draws = backend.generate_to_box(requested) if requested else []
    timing = {"short_decode": perf_counter()-started}
    pending = []
    for (i, offered), (prompt, _, _, _), draw in zip(slots, requested, draws, strict=True):
        value = proposal(short.complete_box(draw.text) or "", offered)
        row = dict(proposal=paid[i]["value"], submitted=len(prompt), draw=asdict(draw), boxed=value)
        rows[i] = row
        if value is None:
            prefix = draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
            choice_list = "\n\nThe numerical choices are " + ", ".join(offered) + "."
            pending.append((row, (prompt + prefix + backend.encode(choice_list + CUE), offered)))
    started = perf_counter()
    readouts = choose_values(backend, scorer, [request for _,request in pending])
    timing["readout"] = perf_counter()-started
    for (row, _), value in zip(pending, readouts, strict=True):
        row["readout"] = value
    return rows, timing


def account(base, row, paid, problem, backend, short):
    offered = options(problem.question)
    draw = row["draw"]
    tokens = draw["token_ids"]
    assert 0 < len(tokens) <= CAP
    assert row["proposal"]==paid["value"] and base[0]==paid["correct"]
    prompt = backend.prepare_control(question_with_proposal(problem, paid["value"]))
    assert row["submitted"]==len(prompt)
    value = proposal(short.complete_box(draw["text"]) or "", offered)
    assert value==row["boxed"]
    generated = base[1]+len(tokens)
    submitted = base[2]+len(prompt)
    if value is not None:
        assert "readout" not in row
        hit = short.score(problem, r"\boxed{" + value + "}")
        return [(hit,generated,submitted)] * len(ARMS)

    output = row["readout"]
    value = output["value"]
    lengths = {v:len(backend.encode(v+"}")) for v in offered}
    assert value in lengths and output["generated"]==lengths[value]
    choice_list = "\n\nThe numerical choices are " + ", ".join(offered) + "."
    expected = len(prompt)+len(tokens)-(draw["finish_reason"]=="eos")
    expected += len(backend.encode(choice_list+CUE))+len(offered)*(max(lengths.values())-1)
    assert output["submitted"]==expected
    generated += output["generated"]
    submitted += expected
    hit = short.score(problem, r"\boxed{" + value + "}")
    guarded = hit if output["margin"]>=READOUT_MARGIN else base[0]
    return [(hit,generated,submitted), (guarded,generated,submitted)]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,keys,ledger,available,original,seeds = data_477(root)
    _,_,_,batches = controls(root,"477")
    paid_folder = root/f"{RAW384}-477-development"
    paid_audit = paid_folder/"AUDIT.json"
    paid_hashes = read(paid_audit)["batches"]
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    scorer_path = portable_voc.source_path(plan["scorer_path"])
    protocol = dict(registration=seal, model=portable_voc.MODEL_SHA, q=portable_voc.Q_SHA,
        sources=sources, paid_readout=portable_voc.hash_file(paid_audit), cap=CAP,
        runner=portable_voc.hash_file(Path(__file__)), scorer=portable_voc.hash_file(scorer_path),
        choice_runner=portable_voc.hash_file(Path(choose_values.__code__.co_filename)))
    output = root/NAME
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest = output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert old["registration"]==protocol
        if old.get("status")=="complete":
            proof = read(output/"AUDIT.json")
            assert proof["registration"]==protocol
            assert all(portable_voc.hash_file(output/"batches"/name)==digest
                       for name,digest in proof["batches"].items())
            return
        state = dict(registration=protocol, status="running", states=0, target=len(keys),
                     errors=0, attempts=0, started=old["started"])
        atomic(manifest,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            scorer = load_score_module(scorer_path)
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            index = {key:i for i,key in enumerate(keys)}
            stop = ACTIONS.index("readout_384")
            alternatives = np.repeat(ledger[:,stop,None],len(ARMS),axis=1)
            legal = np.zeros(alternatives.shape[:2],dtype=bool)
            covered,hashes = set(),{}
            seconds,transitions = defaultdict(Counter),defaultdict(Counter)
            for name,ids,seed,*_ in batches:
                receipt = checked_batch(paid_folder/"batches"/name,paid_hashes[name])
                assert (receipt["ids"],receipt["seed"])==(ids,seed)
                path = output/"batches"/name
                if not path.exists():
                    rows,timing = measure(backend,v60.short,scorer,bank,ids,seed,receipt["rows"])
                    atomic(path,dict(ids=ids,seed=seed,paid=paid_hashes[name],rows=rows,timing=timing))
                saved = read(path)
                assert (saved["ids"],saved["seed"],saved["paid"])==(ids,seed,paid_hashes[name])
                for qid,paid,row in zip(ids,receipt["rows"],saved["rows"],strict=True):
                    key = (qid,seed)
                    assert key not in covered
                    covered.add(key)
                    i = index[key]
                    assert (row is not None)==(paid is not None)==bool(available[i,stop])
                    if row is None:
                        continue
                    base = ledger[i,stop]
                    outcomes = account(base,row,paid,bank[qid],backend,v60.short)
                    alternatives[i] = outcomes
                    legal[i] = True
                    state["attempts"] += 1
                    transitions[seed].update(issued=1, boxed=int(row["boxed"] is not None))
                    for arm,(hit,gen,sub) in zip(ARMS,outcomes,strict=True):
                        transitions[seed].update({arm+"_corrected":int(hit>base[0]),
                            arm+"_spoiled":int(hit<base[0]), arm+"_gen":int(gen-base[1]),
                            arm+"_submitted":int(sub-base[2])})
                seconds[seed].update(saved["timing"])
                hashes[name] = portable_voc.hash_file(path)
                state.update(states=len(covered),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","target","attempts","errors")}),flush=True)
            assert covered==set(keys) and len(covered)==954 and state["attempts"]==273
            short = available & np.array([not name.startswith("long_") for name in ACTIONS])
            original_short = (ledger[:,:,0].astype(bool)&short).any(axis=1)
            newly_correctable = (alternatives[:,:,0].astype(bool)&legal).any(axis=1) & ~original_short
            atomic(output/"AUDIT.json",dict(registration=protocol,batches=hashes,states=954,attempts=273,
                by_seed=transitions, physical_seconds_by_seed=seconds,
                new_correctable_states={int(s):int(newly_correctable[seeds==s].sum()) for s in set(seeds)},
                existing_short_menu=compare(ledger,short,ACTIONS,original,seeds),
                with_proposal_verification=compare(np.column_stack((ledger,alternatives)),
                    np.column_stack((short,legal)),(*ACTIONS,*ARMS),original,seeds),
                scope="Exposed 477 development states only. Pays for the 384 draft, its numerical readout, "
                "and all actual additional submissions and generated tokens. Durations are measured components. "
                "Minimum spend uses known outcomes and is an oracle, not an adaptive policy."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
