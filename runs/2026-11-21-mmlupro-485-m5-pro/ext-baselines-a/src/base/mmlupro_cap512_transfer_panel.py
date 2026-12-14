"""Acquire additional capped-draft actions on the already exposed 485-question panel."""

from collections import Counter
import fcntl
import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_budget_frontier_live import measure as control
from mmlupro_cap512_continuation import CAPS, measure as continuation
from mmlupro_cap512_long_resume import LIMIT
from mmlupro_cap512_raw_readout import NAME as PRIOR, measure as raw_readout
from mmlupro_route_confirmation import BATCH, REG
import portable_voc


NAME = "mmlupro-cap512-transfer-485-development"
REPLAY_CAP = 512
SHORT_CAP = 384
FOLLOW_UP = (*CAPS,LIMIT)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    cross = portable_voc.CROSS
    cross_stamp = portable_voc.hash_file(cross)
    plan = portable_voc.verify_inputs(cross,cross_stamp)
    development_stamp = portable_voc.hash_file(REG)
    development = portable_voc.verify_inputs(REG,development_stamp)
    audited = root/"AUDIT_BY_SEED.json"
    historical = read(audited)
    ids,seeds = plan["ids"],plan["seeds"]
    assert len(set(ids))==len(ids)==historical["questions_per_seed"]==485
    assert historical["regraded_outputs"]==2910 and set(map(str,seeds))==set(historical["metrics_by_seed"])
    assert set(ids).isdisjoint(development["ids"])
    assert plan["original"]==development["original"]
    protocol = dict(cross_registration=cross_stamp,development_registration=development_stamp,
        prior_exposure=portable_voc.hash_file(audited),model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        cap=REPLAY_CAP,short_cap=SHORT_CAP,continuations=FOLLOW_UP,runner=portable_voc.hash_file(Path(__file__)))
    output = root/NAME
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest = output/"manifest.json"
    with (output/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert json.dumps(prior["registration"],sort_keys=True)==json.dumps(protocol,sort_keys=True)
        state = dict(registration=protocol,status="queued",states=0,target=970,errors=0,capped=0,started=prior["started"])
        atomic(manifest,state)
        try:
            previous = root/PRIOR
            with (previous/"worker.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                earlier = read(previous/"manifest.json")
                assert (earlier["status"],earlier["states"],earlier["errors"])==("complete",954,0)
            backend,q,bank = v60.gate.backend_for(cross,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(ids)
            score = load_score_module(Path(development["scorer_path"]))
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            state.update(status="running",updated=utc())
            atomic(manifest,state)
            batches,totals = {},{seed:Counter() for seed in seeds}
            for offset in range(0,len(ids),BATCH):
                group = ids[offset:offset+BATCH]
                for seed in seeds:
                    file = output/"batches"/f"{offset//BATCH:03}-{seed}.json"
                    pairs = [(bank[key],seed) for key in group]
                    if not file.exists():
                        short = control(backend,q,bank,development,score,group,seed,SHORT_CAP)
                        base = control(backend,q,bank,development,score,group,seed,REPLAY_CAP)
                        trials,wall = {},{}
                        for cap in FOLLOW_UP:
                            trials[str(cap)],wall[str(cap)] = continuation(backend,v60.short,score,pairs,base["rows"],cap)
                        direct,direct_time = raw_readout(backend,v60,score,bank,base["rows"])
                        atomic(file,dict(ids=group,seed=seed,base=base,short_cap=short,continuations=trials,readouts=direct,
                                         duration=wall,readout_seconds=direct_time))
                    batch = read(file)
                    assert (batch["ids"],batch["seed"])==(group,seed)
                    for i,row in enumerate(batch["base"]["rows"]):
                        short = batch["short_cap"]["rows"][i]
                        assert (short["id"],short["seed"])==(group[i],seed)
                        assert v60.short.score(bank[group[i]],short["accepted"])==short["correct"]
                        assert (row["id"],row["seed"])==(group[i],seed)
                        assert v60.short.score(bank[group[i]],row["accepted"])==row["correct"]
                        capped = (row["answer"] or {}).get("finish_reason")=="length"
                        assert (batch["readouts"][i] is not None)==capped
                        assert all((batch["continuations"][str(cap)][i] is not None)==capped for cap in FOLLOW_UP)
                        totals[seed].update(states=1,capped=int(capped))
                    batches[file.name] = portable_voc.hash_file(file)
                    state.update(states=sum(x["states"] for x in totals.values()),
                                 capped=sum(x["capped"] for x in totals.values()),updated=utc())
                    atomic(manifest,state)
                    print(json.dumps(dict(states=state["states"],target=970,capped=state["capped"],errors=0)),flush=True)
            assert state["states"]==970 and len(batches)==122
            atomic(output/"ACQUISITION.json",dict(registration=protocol,states=970,batches=batches,
                source_by_seed=totals,finished=utc(),scope="Previously exposed 485-question panel, used only "
                "to improve action-risk training. The 477 development batches still give held estimates."))
            state["status"]="complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"]=utc()
            atomic(manifest,state)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
