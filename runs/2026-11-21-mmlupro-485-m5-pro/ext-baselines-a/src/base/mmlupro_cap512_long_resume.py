"""Measure up to 512 more output tokens after the already paid cap-512 draft."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import NAME as SHORT_RESUME, measure
from mmlupro_route_confirmation import REG
import portable_voc


NAME = "mmlupro-cap512-long-resume-development"
LIMIT = 512


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    original = root/FRONTIER
    prior = root/SHORT_RESUME
    sources = [original/"AUDIT.json",prior/"AUDIT.json"]
    sweep, short = map(read,sources)
    assert portable_voc.hash_file(sources[0]) == short["registration"]["source"]
    assert portable_voc.hash_file(Path(measure.__code__.co_filename)) == short["registration"]["runner"]
    stamp = portable_voc.hash_file(REG)
    assert short["registration"]["registration"] == sweep["registration"]["registration"] == stamp
    assert sweep["registration"]["model"] == short["registration"]["model"] == portable_voc.MODEL_SHA
    assert sweep["registration"]["q"] == short["registration"]["q"] == portable_voc.Q_SHA
    plan = portable_voc.verify_inputs(REG,stamp)
    folder = root/NAME
    (folder/"batches").mkdir(parents=True,exist_ok=True)
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder/"manifest.json"
        protocol = dict(registration=stamp,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,limit=LIMIT,
            runner=portable_voc.hash_file(Path(__file__)),
            sources={str(p.relative_to(root)):portable_voc.hash_file(p) for p in sources})
        state = dict(registration=protocol,status="running",states=0,target=954,decode_calls=0,errors=0,started=utc())
        if manifest.exists():
            previous = read(manifest)
            assert previous["registration"] == protocol
            state["started"] = previous["started"]
        atomic(manifest,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            seen, hashes, capped = set(),{},Counter()
            seconds = defaultdict(Counter)
            for name,digest in sorted(sweep["batches"].items()):
                file = original/"batches"/name
                history = prior/"batches"/name
                assert portable_voc.hash_file(file) == digest
                assert portable_voc.hash_file(history) == short["batches"][name]
                batch, past = read(file),read(history)
                ids,seed = batch["ids"],batch["seed"]
                assert (ids,seed) == (past["ids"],past["seed"])
                rows = batch["arms"]["512"]["rows"]
                pairs = [(bank[qid],seed) for qid in ids]
                output = folder/"batches"/name
                if not output.exists():
                    records, times = measure(backend,v60.short,scorer,pairs,rows,LIMIT)
                    atomic(output,dict(ids=ids,seed=seed,source=digest,rows=records,seconds=times))
                saved = read(output)
                assert (saved["ids"],saved["seed"],saved["source"]) == (ids,seed,digest)
                for qid,row,tested,earlier in zip(ids,rows,saved["rows"],past["trials"]["224"],strict=True):
                    assert (qid,seed) == (row["id"],row["seed"]) and (qid,seed) not in seen
                    seen.add((qid,seed))
                    needs = (row["answer"] or {}).get("finish_reason") == "length"
                    assert (tested is not None) == needs == (earlier is not None)
                    if not needs:
                        continue
                    capped[seed] += 1
                    assert 0 < tested["generated"] <= LIMIT and tested["submitted"] == earlier["submitted"]
                    final = tested if tested["complete"] else tested["readout"]
                    assert final["correct"] == v60.short.score(bank[qid],r"\boxed{"+final["choice"]+"}")
                    # An earlier box reached before its limit must still be the same box.
                    if earlier["complete"] and earlier["finish"] != "length":
                        assert (tested["choice"],tested["generated"]) == (earlier["choice"],earlier["generated"])
                seconds[seed].update(saved["seconds"])
                hashes[name] = portable_voc.hash_file(output)
                state.update(states=len(seen), decode_calls=sum(capped.values()),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","decode_calls","errors")}),flush=True)
            assert len(seen) == 954 and capped == {103303:69,103307:82} and len(hashes) == 120
            atomic(folder/"ACQUISITION.json",dict(registration=protocol,states=len(seen),batches=hashes,
                caps_by_seed=capped,component_seconds=seconds,finished=utc()))
            state["status"] = "complete"
        except BaseException as err:
            state.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
