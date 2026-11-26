"""Fill the independent retry records missing after increasing the terminal cap."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_blind_restart import measure
from mmlupro_bounded_correction import correction
from mmlupro_budget_frontier_live import NAME as SWEEP
from mmlupro_route_confirmation import REG
import portable_voc


NAME = "mmlupro-cap512-complete-retry-panel-development"


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    sources = tuple(root / folder for folder in (SWEEP,"mmlupro-bounded-correction-development",
                                                "mmlupro-blind-restart-development"))
    paths = (sources[0]/"AUDIT.json",sources[1]/"AUDIT.json",sources[2]/"ACQUISITION.json")
    sweep, short, blind = map(read,paths)
    stamp = portable_voc.hash_file(REG)
    assert all(file["registration"]["registration"] == stamp for file in (sweep,short,blind))
    plan = portable_voc.verify_inputs(REG, stamp)
    for data, action in ((short,correction),(blind,measure)):
        assert data["registration"]["runner"] == portable_voc.hash_file(Path(action.__code__.co_filename))
    assert sweep["registration"]["model"] == blind["registration"]["model"] == short["registration"]["model_sha256"] == portable_voc.MODEL_SHA
    assert sweep["registration"]["q"] == blind["registration"]["q"] == short["registration"]["frozen_q_sha256"] == portable_voc.Q_SHA
    target = root/NAME
    (target/"batches").mkdir(exist_ok=True,parents=True)
    with (target/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = target/"manifest.json"
        protocol = dict(registration=stamp,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
            runner=portable_voc.hash_file(Path(__file__)),sources={str(p.relative_to(root)):portable_voc.hash_file(p) for p in paths})
        state = dict(registration=protocol,status="running",states=0,target=954,new_states=0,errors=0,started=utc())
        if manifest.exists():
            previous = read(manifest)
            assert previous["registration"] == protocol
            state["started"] = previous["started"]
        atomic(manifest,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA and set(bank) == set(plan["ids"])
            scorer = load_score_module(Path(plan["scorer_path"]))
            hashes, new, seen = {}, Counter(), set()
            seconds = defaultdict(Counter)
            for name in sorted(sweep["batches"]):
                files = [p/"batches"/name for p in sources]
                expected = [data["batches"][name] for data in (sweep,short,blind)]
                assert list(map(portable_voc.hash_file,files)) == expected
                batch,r,b = map(read,files)
                ids,seed = batch["ids"],batch["seed"]
                assert all((data["ids"],data["seed"]) == (ids,seed) for data in (r,b))
                assert len(r["arms"]["restart_short"][0]) == len(ids)
                assert all(entry is not None for entry in r["arms"]["restart_short"][0])
                rows = batch["arms"]["512"]["rows"]
                selected = [i for i,(row,old) in enumerate(zip(rows,b["rows"],strict=True))
                            if old is None and (row["answer"] or {}).get("finish_reason") not in (None,"length")]
                subset = [ids[i] for i in selected]
                file = target/"batches"/name
                if not file.exists():
                    drafts = [rows[i] for i in selected]
                    if subset:
                        solo,elapsed = measure(backend,v60.short,scorer,bank,dict(ids=subset,seed=seed,rows=drafts))
                    else:
                        solo,elapsed = [],{}
                    atomic(file,dict(ids=ids,seed=seed,source_hashes=expected,new_ids=subset,
                        blind=dict(zip(subset,solo,strict=True)),seconds=elapsed))
                entry = read(file)
                assert (entry["ids"],entry["seed"],entry["source_hashes"],entry["new_ids"]) == (ids,seed,expected,subset)
                assert set(entry["blind"]) == set(subset)
                for qid in subset:
                    profile = entry["blind"][qid]
                    for profile_limit in profile["profiles"].values():
                        sel = profile_limit if profile_limit["direct_choice"] else profile_limit["readout"]
                        val = sel.get("direct_choice") or sel["choice"]
                        assert sel["correct"] == v60.short.score(bank[qid],r"\boxed{"+val+"}")
                for qid in ids:
                    assert (qid,seed) not in seen
                    seen.add((qid,seed))
                hashes[name] = portable_voc.hash_file(file)
                new[seed] += len(subset)
                seconds[seed].update(entry["seconds"])
                state.update(states=len(seen),new_states=sum(new.values()),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","new_states","errors")}),flush=True)
            assert new == {103303:66,103307:56} and len(seen) == 954 and len(hashes) == 120
            atomic(target/"ACQUISITION.json",dict(registration=protocol,states=len(seen),batches=hashes,
                new_states=new,component_seconds=seconds,finished=utc()))
            state["status"] = "complete"
        except BaseException as err:
            state.update(status="interrupted",errors=1,error=f"{type(err).__name__}: {err}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
