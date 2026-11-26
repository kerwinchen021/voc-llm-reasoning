"""Run one preregistered, matched evaluation on the reserved MMLU-Pro panel."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import shutil
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_continuation import LABELS, MODES
from mmlupro_cap512_live_gate import collect as candidate
from mmlupro_cap512_long_resume import LIMIT
from mmlupro_cap512_raw_readout import ACTIONS as RAW_ACTIONS
from mmlupro_route_confirmation import BATCH, REG, SEEDS, options
from voc_baseline.grading import numeric_value
import portable_voc


RESERVE = portable_voc.PROJECT/"mmlupro-common-unit-choices-v1"
SEAL = "73032d226a86533d852740b1e705d736767c7485a702953fc07ef62b414d029b"
ARMS = ("original70","candidate")
STATES = 1694


def environment():
    packages = ("mlx","mlx-lm","transformers","tokenizers","numpy","scipy")
    return dict(python=platform.python_version(),machine=platform.machine(),macos=platform.mac_ver()[0],
                packages={name:version(name) for name in packages})


def check_candidate(folder):
    audit_path, weight_path = folder/"AUDIT.json",folder/"FULL_DEV_WEIGHTS.json"
    audit, weights = (json.loads(path.read_text()) for path in (audit_path,weight_path))
    assert audit["products"][weight_path.name]==portable_voc.hash_file(weight_path)
    assert (weights["model"],weights["q"])==(portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    assert weights["development_sha256"]==portable_voc.hash_file(REG.with_name("cohort477.jsonl"))
    assert audit["states"]==954 and set(weights["folds"])=={"0"}
    assert set(audit["held_scoring"])=={str(seed) for seed in SEEDS}
    ready = all(row["n"]==477 and row["delta_pp"]>=.1 and row["generated_saving_pct"]>=50
                for row in audit["held_scoring"].values())
    if not (ready and audit["held_assessment_ready"] and weights["held_assessment_ready"]):
        raise ValueError("The candidate has not met the paired development criterion.")
    stages = weights["folds"]["0"]
    supported = (*LABELS,*(f"long_{mode}_{LIMIT}" for mode in MODES),*RAW_ACTIONS)
    assert set(stages["continuation"]["actions"])<=set(supported)
    assert set(stages["restart"]["actions"])<={"restart_short","blind_readout_224"}
    return audit_path,weight_path


def register(folder, output):
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    audit, weights = check_candidate(folder)
    runtime_check = None
    if read(weights)["algorithm"]=="cap512_pooled_raw_risk_v1":
        runtime_check = folder/"RUNTIME_CHECK.json"
        observed = read(runtime_check)
        assert observed["candidate_sha256"]==portable_voc.hash_file(weights)
        assert observed["live_runner_sha256"]==portable_voc.hash_file(Path(candidate.__code__.co_filename))
        assert set(observed["checks"])=={str(seed) for seed in SEEDS}
        assert observed["guard_rejection"]["paid_submitted"]>0
    raw, exposure = RESERVE/"cohort847.jsonl",RESERVE/"EXPOSURE_AUDIT.json"
    reserve = read(exposure)
    assert reserve["model_run"] is False and reserve["questions"]==847
    assert portable_voc.hash_file(raw)==reserve["cohort_sha256"]==SEAL
    development = portable_voc.hash_file(REG)
    source = portable_voc.verify_inputs(REG,development)
    records = list(map(json.loads,raw.read_text().splitlines()))
    ids = [row["id"] for row in records]
    assert len(set(ids))==len(ids)==847 and set(ids).isdisjoint(source["ids"])
    for row in records:
        offered = options(row["question"])
        values = set(map(numeric_value,offered))
        assert len(values)==len(offered)==len(row["author_options"])
        assert numeric_value(row["answer"]) in values
    output.mkdir(parents=True,exist_ok=False)
    scorer = Path(source["scorer_path"])
    copied = []
    files = [raw,exposure,audit,weights,REG.with_name("controller.json"),scorer]
    if runtime_check:
        files.append(runtime_check)
    for path in files:
        target = output/path.name
        shutil.copyfile(path,target)
        copied.append(target)
    settings = read(REG.with_name("run.json"))
    settings.update(name=output.name,seeds=SEEDS)
    settings["data"]["path"] = raw.name
    atomic(output/"run.json",settings)
    code = [Path(__file__),Path(candidate.__code__.co_filename), REG,
            *(Path(name) for name in ("mmlupro_cap512_frozen_gate.py","mmlupro_cap512_joint_routing.py",
                                      "mmlupro_cap512_retry_risk.py","mmlupro_cap512_raw_readout.py",
                                      "mmlupro_route_confirmation.py"))]
    artifacts = {str(path.resolve()):portable_voc.hash_file(path) for path in (*copied,*code,output/"run.json")}
    atomic(output/"REGISTRATION.json",dict(created=utc(),ids=ids,seeds=SEEDS,batch=BATCH,arms=ARMS,cohort_sha256=SEAL,
        original=source["original"],phase=source["phase"],locked_v60_arm=source["locked_v60_arm"],
        model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,weights=weights.name,scorer=scorer.name,
        development_registration=development,artifacts=artifacts,
        environment=environment(),
        decision="At least +0.10 accuracy points and half the baseline generation budget, for each seed.",
        accounting="Include all requests, repeated inputs and scored option inputs. Charge the selected option's "
        "length for readout. Randomize arm order within paired batches. Time each arm from its first policy decision "
        "through final answer, with model loading and warm-up separate."))


def baseline(backend, q, v60, pairs):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    start = perf_counter()
    rows = v60.short.original(meter,q,pairs)
    seconds = perf_counter()-start
    assert sum(row["output_tokens"] for row in rows)==meter.generated
    assert sum(row["input_tokens_submitted"] for row in rows)==meter.submitted
    return dict(rows=rows,generated=meter.generated,submitted=meter.submitted,seconds=seconds)


def summarize(receipts):
    paired = np.asarray(receipts)
    assert paired.ndim==4 and paired.shape[1:]==(len(SEEDS),len(ARMS),5)
    rng = np.random.default_rng(103313)
    sample = rng.integers(len(paired),size=(20000,len(paired)))
    boot = paired[...,:2][sample].sum(axis=1)
    accuracy = 100*(boot[:,:,1,1]-boot[:,:,0,1])/boot[:,:,0,0]
    report = {}
    for i,seed in enumerate(SEEDS):
        arms = {}
        for name,row in zip(ARMS,paired[:,i].sum(axis=0),strict=True):
            n,correct,gen,submitted = map(int,row[:4])
            arms[name] = dict(n=n,correct=correct,accuracy_pct=100*correct/n,generated=gen,
                submitted=submitted,total=gen+submitted,seconds=float(row[4]),seconds_per_question=float(row[4])/n,
                generated_per_question=gen/n,total_per_question=(gen+submitted)/n)
        old,new = (arms[name] for name in ARMS)
        assert new["n"]==old["n"]
        delta = 100*(new["correct"]-old["correct"])/old["n"]
        savings = {k+"_saving_pct":100*(1-new[k]/old[k]) for k in ("generated","total","seconds")}
        report[seed] = dict(arms=arms,delta_pp=delta,**savings,passes=delta>=.1 and 2*new["generated"]<=old["generated"],
            accuracy_paired95_pp=np.quantile(accuracy[:,i],[.025,.975]).tolist())
    return report


def run(output):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent, read

    registration = output/"REGISTRATION.json"
    lock = portable_voc.hash_file(registration)
    plan = read(registration)
    for path,digest in plan["artifacts"].items():
        assert portable_voc.hash_file(Path(path))==digest
    portable_voc.verify_inputs(REG,plan["development_registration"])
    assert (plan["seeds"],plan["arms"],plan["batch"])==(list(SEEDS),list(ARMS),BATCH)
    assert (plan["cohort_sha256"],plan["model"],plan["q"])==(SEAL,portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    assert plan["environment"]==environment()
    assert portable_voc.hash_file(output/"cohort847.jsonl")==SEAL
    check_candidate(output)
    weights = read(output/plan["weights"])
    subjects = {x["id"]:dict(question=x["question"],category=x["category"])
                for x in map(json.loads,(output/"cohort847.jsonl").read_text().splitlines())}
    assert len(subjects)==847 and set(subjects)==set(plan["ids"])
    batches,manifest = output/"batches",output/"manifest.json"
    batches.mkdir(exist_ok=True)
    with (output/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(registration=lock,started=utc())
        assert prior["registration"]==lock
        status = dict(registration=lock,started=prior["started"],status="running",states=0,target=STATES,errors=0)
        atomic(manifest,status)
        try:
            backend,q,bank = v60.gate.backend_for(registration,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(subjects)
            scorer = load_score_module(output/plan["scorer"])
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(BATCH)])
            receipts,hashes,actions = [],{},{seed:Counter() for seed in SEEDS}
            for offset in range(0,len(bank),BATCH):
                ids = plan["ids"][offset:offset+BATCH]
                group = []
                for seed in SEEDS:
                    order = list(ARMS)
                    random.Random(sha256(f"{lock}|{offset}|{seed}".encode()).digest()).shuffle(order)
                    path = batches/f"{offset//BATCH:03}-{seed}.json"
                    if not path.exists():
                        pairs,arms = [(bank[key],seed) for key in ids],{}
                        for arm in order:
                            if arm=="original70":
                                arms[arm] = baseline(backend,q,v60,pairs)
                            else:
                                arms[arm] = candidate(backend,q,v60,plan,scorer,pairs,
                                                      [subjects[key] for key in ids],weights,0)
                        atomic(path,dict(ids=ids,seed=seed,order=order,registration=lock,arms=arms))
                    saved = read(path)
                    assert (saved["ids"],saved["seed"],saved["order"],saved["registration"])==(ids,seed,order,lock)
                    tally = []
                    for arm in ARMS:
                        measured = saved["arms"][arm]
                        hits = 0
                        for key,row in zip(ids,measured["rows"],strict=True):
                            assert row["seed"]==seed
                            if arm=="original70":
                                assert row["problem_id"]==key
                                correct,used = parent.regrade(row,bank[key])
                                assert used==row["output_tokens"]
                            else:
                                assert row["id"]==key
                                correct = v60.short.score(bank[key],row["answer"])
                                actions[seed].update([row["action"]])
                            assert correct==row["correct"]
                            hits += correct
                        tally.append([len(ids),hits,measured["generated"],measured["submitted"],measured["seconds"]])
                    group.append(tally)
                    hashes[path.name] = portable_voc.hash_file(path)
                    status.update(states=status["states"]+len(ids),updated=utc())
                    atomic(manifest,status)
                    print(json.dumps(dict(states=status["states"],target=STATES,errors=0)),flush=True)
                receipts.append(group)
            assert status["states"]==STATES and len(hashes)==212
            by_seed = summarize(receipts)
            atomic(output/"INDEPENDENT_RESULT.json",dict(registration=lock,batches=hashes,by_seed=by_seed,actions=actions,
                pass_both_seeds=all(row["passes"] for row in by_seed.values()),finished=utc()))
            status["status"]="complete"
        except BaseException as error:
            status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            status["updated"]=utc()
            atomic(manifest,status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    for mode in ("register","check"):
        p = sub.add_parser(mode)
        p.add_argument("candidate",type=Path)
        if mode=="register":
            p.add_argument("output",type=Path)
    sub.add_parser("collect").add_argument("output",type=Path)
    args = parser.parse_args()
    if args.mode=="register":
        register(args.candidate,args.output)
    elif args.mode=="check":
        check_candidate(args.candidate)
    else:
        run(args.output)
