"""Acquire an independent short recourse for the exposed 477 panel's capped drafts."""

from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_blind_restart import CAPS, measure
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap_action_budget_floor import compare
from mmlupro_initial_cap_checkpoint import checkpoint, controls
from mmlupro_mixed_action_headroom import ACTIONS, data_477
from mmlupro_route_confirmation import BATCH, REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-blind-recourse-development"
BLIND = tuple(f"after_384_blind_{mode}_{cap}" for cap in CAPS for mode in ("readout","guarded"))


def account(base, receipt, cap, problem, score):
    profile = receipt["profiles"][str(cap)]
    generated,submitted = profile["generated"],profile["submitted"]
    assert generated==min(cap,len(receipt["draw"]["token_ids"])) and submitted==receipt["prompt_tokens"]
    if profile["direct_choice"] is not None:
        choice,correct = profile["direct_choice"],profile["correct"]
        result = (correct,base[1]+generated,base[2]+submitted)
        guarded = result
    else:
        r = profile["readout"]
        choice,correct = r["choice"],r["correct"]
        generated += r["generated"]
        submitted += r["submitted"]
        result = (correct,base[1]+generated,base[2]+submitted)
        guarded = result if r["margin"]>=READOUT_MARGIN else (base[0],result[1],result[2])
    assert correct==score(problem,r"\boxed{"+choice+"}")
    return result,guarded


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,keys,ledger,available,original,seeds = data_477(root)
    _,_,registered_seeds,batches = controls(root,"477")
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    scorer_path = portable_voc.source_path(plan["scorer_path"])
    protocol = dict(registration=seal,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,source=sources,
        runner=portable_voc.hash_file(Path(__file__)),blind=portable_voc.hash_file(Path(measure.__code__.co_filename)),
        scorer=portable_voc.hash_file(scorer_path),caps=CAPS)
    output = root/NAME
    (output/"batches").mkdir(parents=True,exist_ok=True)
    manifest = output/"manifest.json"
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert json.dumps(protocol,sort_keys=True)==json.dumps(old["registration"],sort_keys=True)
        if old.get("status")=="complete":
            proof = read(output/"AUDIT.json")
            assert all(portable_voc.hash_file(output/"batches"/name)==digest for name,digest in proof["batches"].items())
            return
        state = dict(registration=protocol,status="running",states=0,target=len(keys),errors=0,attempts=0,started=old["started"])
        atomic(manifest,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(plan["ids"])
            scorer = load_score_module(scorer_path)
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            index = {key:i for i,key in enumerate(keys)}
            stop = ACTIONS.index("readout_384")
            alt = np.repeat(ledger[:,stop,None],len(BLIND),axis=1)
            legal = np.zeros(alt.shape[:2],dtype=bool)
            covered,hashes,seconds = set(),{},defaultdict(Counter)
            for name,ids,seed,short,long,_ in batches:
                assert seed in registered_seeds
                path = output/"batches"/name
                anchor = sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
                requested = [checkpoint(a,b) for a,b in zip(short["rows"],long["rows"],strict=True)]
                if not path.exists():
                    rows,duration = measure(backend,v60.short,scorer,bank,short,selected=requested)
                    atomic(path,dict(ids=ids,seed=seed,source=anchor,rows=rows,timing=duration))
                saved = read(path)
                assert (saved["ids"],saved["seed"],saved["source"])==(ids,seed,anchor)
                for qid,eligible,r in zip(ids,requested,saved["rows"],strict=True):
                    key = (qid,seed)
                    assert key not in covered
                    covered.add(key)
                    i = index[key]
                    assert (r is not None)==eligible==bool(available[i,stop])
                    if eligible:
                        alt[i] = [value for cap in CAPS for value in account(ledger[i,stop],r,cap,bank[qid],v60.short.score)]
                        legal[i] = True
                        state["attempts"] += 1
                seconds[seed].update(saved["timing"])
                hashes[name] = portable_voc.hash_file(path)
                state.update(states=len(covered),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","target","attempts","errors")}),flush=True)
            assert covered==set(keys) and len(covered)==954 and state["attempts"]==273
            can_fix = (ledger[:,:,0].astype(bool)&available).any(axis=1)
            extra = ((alt[:,:,0].astype(bool)&legal).any(axis=1) & ~can_fix)
            short_only = available & np.array([not name.startswith("long_") for name in ACTIONS])
            atomic(output/"AUDIT.json",dict(registration=protocol,batches=hashes,states=954,attempts=273,
                by_seed_temporal_components=seconds,new_correctable_states={int(s):int(extra[seeds==s].sum()) for s in np.unique(seeds)},
                existing_short_menu=compare(ledger,short_only,ACTIONS,original,seeds),
                with_blind_recourse=compare(np.column_stack((ledger,alt)),np.column_stack((short_only,legal)),
                                            (*ACTIONS,*BLIND),original,seeds),
                scope="Exposed development questions. Measure up to 224 independent tokens and score the "
                "112-token prefix as well. Charge the paid 384 answer and its readout plus all recourse "
                "inputs and outputs. The minimum-spend comparisons are hindsight; component durations "
                "are physical, and no new policy or independent result is measured."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
