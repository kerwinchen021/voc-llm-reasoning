"""Measure a 320-token continuation of a capped 512-token answer draft."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_continuation import NAME as SHORT_RESUME, account, measure
from mmlupro_cap512_long_resume import NAME as LONG_RESUME
from mmlupro_cap_action_budget_floor import compare
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_mixed_action_headroom import ACTIONS, data_477
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import grade_answer


LIMIT = 320
NAME = "mmlupro-cap512-mid-resume-development"
ARMS = tuple(f"mid_{mode}_{LIMIT}" for mode in ("box","readout","guarded_readout"))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,keys,ledger,available,original,seeds = data_477(root)
    _,questions,_,batches = controls(root,"477")
    short = root/SHORT_RESUME/"AUDIT.json"
    long = root/LONG_RESUME/"ACQUISITION.json"
    short_hashes,long_hashes = (read(p)["batches"] for p in (short,long))
    seal = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,seal)
    scorer_path = portable_voc.source_path(plan["scorer_path"])
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    protocol = dict(registration=seal,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,limit=LIMIT,
        runner=portable_voc.hash_file(Path(__file__)),measurement=portable_voc.hash_file(Path(measure.__code__.co_filename)),
        sources={**sources,**{str(p.relative_to(root)):portable_voc.hash_file(p) for p in (short,long)}},
        scorer=portable_voc.hash_file(scorer_path),tokenizer=portable_voc.hash_file(tokenizer_path))
    folder = root/NAME
    (folder/"batches").mkdir(parents=True,exist_ok=True)
    manifest = folder/"manifest.json"
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        before = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert before["registration"]==protocol
        if before.get("status")=="complete":
            proof = read(folder/"AUDIT.json")
            assert proof["registration"]==protocol
            assert all(portable_voc.hash_file(folder/"batches"/name)==digest for name,digest in proof["batches"].items())
            return
        state = dict(registration=protocol,started=before["started"],status="running",states=0,target=len(keys),
                     attempts=0,errors=0)
        atomic(manifest,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(questions)
            scorer = load_score_module(scorer_path)
            index = {key:i for i,key in enumerate(keys)}
            visits,hashes = set(),{}
            totals,times = defaultdict(Counter),defaultdict(Counter)
            alternatives = np.repeat(ledger[:,:1],len(ARMS),axis=1)
            eligible = np.zeros(alternatives.shape[:2],dtype=bool)
            for name,ids,seed,_,base,_ in batches:
                cap224 = checked_batch(short.parent/"batches"/name,short_hashes[name])
                cap512 = checked_batch(long.parent/"batches"/name,long_hashes[name])
                assert (cap224["ids"],cap224["seed"])==(ids,seed)==(cap512["ids"],cap512["seed"])
                destination = folder/"batches"/name
                anchor = [short_hashes[name],long_hashes[name]]
                rows = base["rows"]
                if not destination.exists():
                    trials,seconds = measure(backend,v60.short,scorer,[(bank[qid],seed) for qid in ids],rows,LIMIT)
                    atomic(destination,dict(ids=ids,seed=seed,anchors=anchor,rows=trials,seconds=seconds))
                saved = read(destination)
                assert (saved["ids"],saved["seed"],saved["anchors"])==(ids,seed,anchor)
                fixed = reconcile(base,tokenizer)
                for qid,row,trial,lo,hi,(hit,out,sub) in zip(ids,rows,saved["rows"],cap224["trials"]["224"],
                        cap512["rows"],fixed,strict=True):
                    key = (qid,seed)
                    assert key not in visits and key==(row["id"],row["seed"])
                    visits.add(key)
                    i = index[key]
                    assert tuple(ledger[i,0])==(hit,out,sub)
                    assert (trial is not None)==(lo is not None)==(hi is not None)==bool(available[i,1])
                    if trial is None:
                        continue
                    assert trial["submitted"]==lo["submitted"]==hi["submitted"]
                    assert lo["generated"]<=trial["generated"]<=hi["generated"] and trial["generated"]<=LIMIT
                    for prefix,later in ((lo,trial),(trial,hi)):
                        if prefix["complete"] and prefix["finish"]!="length":
                            assert (prefix["choice"],prefix["generated"])==(later["choice"],later["generated"])
                    verdict = trial if trial["complete"] else trial["readout"]
                    item = questions[qid]
                    assert verdict["correct"]==grade_answer(r"\boxed{"+verdict["choice"]+"}",item["answer"],item["grader"]).correct
                    outcomes = account(row,trial,sub)
                    alternatives[i] = outcomes
                    eligible[i] = True
                    for arm,(correct,generated,submitted) in zip(ARMS,outcomes,strict=True):
                        totals[seed].update({arm+"_correct":correct,arm+"_generated":generated,arm+"_submitted":submitted})
                    state["attempts"] += 1
                hashes[name] = portable_voc.hash_file(destination)
                times[seed].update(saved["seconds"])
                state.update(states=len(visits),updated=utc())
                atomic(manifest,state)
                print(json.dumps({k:state[k] for k in ("states","target","attempts","errors")}),flush=True)
            assert visits==set(keys) and len(visits)==954 and state["attempts"]==151
            short_menu = available & np.asarray([not label.startswith("long_") for label in ACTIONS])
            atomic(folder/"AUDIT.json",dict(registration=protocol,batches=hashes,states=len(visits),calls=151,
                by_seed=totals,component_seconds=times,without_mid_cap=compare(ledger,short_menu,ACTIONS,original,seeds),
                with_mid_cap=compare(np.column_stack((ledger,alternatives)),np.column_stack((short_menu,eligible)),
                    (*ACTIONS,*ARMS),original,seeds),scope="Exposed 477 development states. Actual continuation "
                    "and readout costs are recorded. Minimum-cost comparison has hindsight; component timings "
                    "are physical. No adaptive policy or independent inference is measured."))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
