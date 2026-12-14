"""Measure a short independently sampled terminal answer from the paid native state."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mathbench_choice_readout import load_score_module
from mmlupro_bounded_correction import proposal
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_route_confirmation import REG, late_choice, options
import portable_voc


NAME = "mmlupro-cap512-native-retry-development"
LIMIT = 128
TEMPERATURE = .55
PHASE = "mmlupro-cap512-uncapped-native-retry-v1"


def measure(backend, v60, bank, scorer, ids, seed, rows):
    from voc_controller.state import State

    selected = [i for i,row in enumerate(rows)
                if (row["answer"] or {}).get("finish_reason") not in (None,"length")]
    pairs = [(bank[ids[i]],seed) for i in selected]
    states = [State.from_dict(rows[i]["state"]) for i in selected]
    assert all(s.finish_reason != "eos" for s in states)
    submitted = [len(v60.short.complete_state_input(backend,state)) for state in states]
    clock = perf_counter()
    draws = v60.decode(backend,pairs,states,TEMPERATURE,LIMIT,PHASE)
    decode_seconds = perf_counter()-clock
    guesses, observed = [],[None]*len(ids)
    for i, (problem,_), state, answer, cost in zip(selected,pairs,states,draws,submitted,strict=True):
        assert answer and 0<len(answer["token_ids"])<=LIMIT
        choice, route = v60.interpret(problem,state,answer)
        initial = proposal(choice,options(problem.question))
        observed[i] = dict(direct_value=initial,submitted=cost,generated=len(answer["token_ids"]),
                           correct=int(v60.short.score(problem,choice)),finish=answer["finish_reason"])
        guesses.append(dict(answer=answer,accepted=choice,route=route,ledger={},output_tokens=len(answer["token_ids"])))
    clock = perf_counter()
    extra_in, extra_out = late_choice(backend,v60.short,pairs,states,guesses,scorer) if pairs else (0,0)
    readout_seconds = perf_counter()-clock
    for i,(problem,_),candidate in zip(selected,pairs,guesses,strict=True):
        receipt = observed[i]
        chosen = proposal(candidate["accepted"],options(problem.question))
        assert chosen is not None
        receipt["value"] = chosen
        receipt["correct"] = int(v60.short.score(problem,r"\boxed{"+chosen+"}"))
        readout = candidate.get("late_readout")
        assert (readout is not None) == (receipt["direct_value"] is None)
        if readout:
            receipt["readout"] = readout
    actual = [row["readout"] for row in observed if row and "readout" in row]
    assert (sum(r["submitted"] for r in actual),sum(r["selected_output_charge"] for r in actual)) == (extra_in,extra_out)
    return observed,dict(decode=decode_seconds,readout=readout_seconds)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    source = root/FRONTIER
    path = source/"AUDIT.json"
    panel = read(path)
    state = read(source/"manifest.json")
    assert state["status"] == "complete" and panel["registration"] == state["registration"]
    stamp = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,stamp)
    assert (panel["registration"]["model"],panel["registration"]["q"],panel["registration"]["registration"]) == (
        portable_voc.MODEL_SHA,portable_voc.Q_SHA,stamp)
    output = root/NAME
    (output/"batches").mkdir(exist_ok=True,parents=True)
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = output/"manifest.json"
        protocol = dict(registration=stamp,source=portable_voc.hash_file(path),runner=portable_voc.hash_file(Path(__file__)),
            model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,limit=LIMIT,temperature=TEMPERATURE,phase=PHASE,
            scorer=portable_voc.hash_file(Path(plan["scorer_path"])))
        status = dict(status="running",registration=protocol,states=0,target=954,decode_calls=0,errors=0,started=utc())
        if manifest.exists():
            last = read(manifest)
            assert last["registration"] == protocol
            status["started"] = last["started"]
        atomic(manifest,status)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            hashes,seen,counters,timing = {},set(),defaultdict(Counter),defaultdict(Counter)
            for name,digest in sorted(panel["batches"].items()):
                evidence = source/"batches"/name
                assert portable_voc.hash_file(evidence) == digest
                batch = read(evidence)
                ids,seed,original = batch["ids"],batch["seed"],batch["arms"]["512"]["rows"]
                saved = output/"batches"/name
                if not saved.exists():
                    rows,times = measure(backend,v60,bank,scorer,ids,seed,original)
                    atomic(saved,dict(ids=ids,seed=seed,source=digest,rows=rows,seconds=times))
                receipt = read(saved)
                assert (receipt["ids"],receipt["seed"],receipt["source"]) == (ids,seed,digest)
                for qid,before,after in zip(ids,original,receipt["rows"],strict=True):
                    assert (qid,seed) == (before["id"],before["seed"]) and (qid,seed) not in seen
                    seen.add((qid,seed))
                    expected = (before["answer"] or {}).get("finish_reason") not in (None,"length")
                    assert (after is not None) == expected
                    if not expected:
                        continue
                    assert after["correct"] == v60.short.score(bank[qid],r"\boxed{"+after["value"]+"}")
                    addon = after.get("readout",{})
                    counters[seed].update(calls=1,direct=int(bool(after["direct_value"])),
                        corrects=int(after["correct"]>before["correct"]),regresses=int(after["correct"]<before["correct"]),
                        submitted=after["submitted"]+addon.get("submitted",0),
                        generated=after["generated"]+addon.get("selected_output_charge",0))
                hashes[name] = portable_voc.hash_file(saved)
                timing[seed].update(receipt["seconds"])
                status.update(states=len(seen), decode_calls=sum(v["calls"] for v in counters.values()),updated=utc())
                atomic(manifest,status)
                print(json.dumps({k:status[k] for k in ("states","decode_calls","errors")}),flush=True)
            assert len(seen) == 954 and status["decode_calls"] == 803 and len(hashes) == 120
            atomic(output/"ACQUISITION.json",dict(registration=protocol,states=len(seen),batches=hashes,
                counts=counters,component_seconds=timing,finished=utc(),scope="Exposed development only. "
                "Retain the same paid native reasoning and sample a 128-token terminal answer separately. "
                "Perform numeric readout only when necessary, paying its input and output separately."))
            status["status"] = "complete"
        except BaseException as err:
            status.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            status["updated"] = utc()
            atomic(manifest,status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
