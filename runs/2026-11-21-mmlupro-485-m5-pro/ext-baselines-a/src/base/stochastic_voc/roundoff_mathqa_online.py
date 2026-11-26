"""Run the guarded answer policy on a locked, independently sampled numeric MathQA panel."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import continuation_gate as backend_factory
from stochastic_voc import evidence_restart as base
from stochastic_voc import evidence_restart_scale_confirm as source
from stochastic_voc import prepare_roundoff_mathqa as data
from stochastic_voc import short_path as short
from stochastic_voc import verify_roundoff_guard as guard
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings


REG = data.ROOT / "REGISTRATION.json"
DEST = Path("outputs") / f"stochastic-{data.NAME}-metal"
SEEDS = (101071, 101081)
ARMS = ("original70", "candidate")
BATCH = 8


def register():
    if REG.exists():
        raise FileExistsError(REG)
    prior = verify_inputs(source.REGISTRATION, digest(source.REGISTRATION))
    lock = json.loads(base.FROZEN.read_text())
    assert lock["arm"] == "greedy" and not lock["bounded_restart"]
    ids = [row["id"] for row in read_jsonl(data.COHORT)]
    receipt = data.ROOT / "EXPOSURE_AUDIT.json"
    assert len(set(ids)) == data.COUNT and ids == json.loads(receipt.read_text())["ids"]
    cfg = json.loads(source.REGISTRATION.with_name("run.json").read_text())
    cfg.update(name=data.NAME, seeds=list(SEEDS))
    cfg["data"]["path"] = data.COHORT.name
    config = data.ROOT / "run.json"
    controller = data.ROOT / "controller.json"
    write(config, cfg)
    write(controller, json.loads(source.REGISTRATION.with_name("controller.json").read_text()))
    inputs = {Path(p) for p in prior["sha256"] if p.endswith(".py")}
    inputs.update((data.COHORT, receipt, config, controller, base.FROZEN, Path(prior["original"]["path"]),
                   Path(__file__), Path(guard.__file__), Path(data.__file__)))
    write(REG, dict(created_utc=utc(), ids=ids, seeds=list(SEEDS), arms=list(ARMS), original=prior["original"],
         role="Prospective online transfer of the frozen v60 policy with a numeric roundoff guard.",
         method="Use greedy answer decoding and retain VERIFY, short completion, and independent RESTART. "
                "A proposed arithmetic replacement that differs only by roundoff keeps the existing numeric answer.",
         primary="Compare accuracy by seed, paired overall accuracy, full generated tokens and measured time. "
                 "Resample eight-question hardware batches with both paired seeds. Count guard changes separately.",
         sha256={str(p):digest(p) for p in sorted(inputs)}))
    print(json.dumps(dict(questions=len(ids),seeds=SEEDS,registration_sha256=digest(REG))))


def atomic(path, record):
    temp = path.with_suffix(".partial")
    write(temp, record)
    temp.replace(path)


def paths(plan):
    for offset in range(0, len(plan["ids"]), BATCH):
        group = offset//BATCH
        ids = plan["ids"][offset:offset+BATCH]
        for seed in SEEDS:
            yield DEST/f"batches/{group:03d}-{seed}.json", group, ids, seed


def candidate(backend, router, pairs):
    states = base.checkpoint(backend, pairs, 64)
    phase = short.finalize.JOB+"-"+short.p13.JOB+"-v19-answer"
    first = base.decode(backend,pairs,states,0.,base.FIRST_CAP,phase)
    rows = base.candidate(backend,router,pairs,states,first,"greedy")
    for (problem, _), row in zip(pairs,rows,strict=True):
        keep = guard.review(problem,row)
        if keep:
            row["verified_before_roundoff_guard"] = row["accepted"]
            row["accepted"] = keep
            row["correct"] = short.score(problem,keep)
    return rows


def collect(plan):
    backend,router,bank = backend_factory.backend_for(REG,plan)
    registered_sha = digest(REG)
    count = sum(path.exists() for path, _, _, _ in paths(plan)) * BATCH
    start = DEST/"manifest.json"
    previous = json.loads(start.read_text()) if start.exists() else {}
    assert previous.get("registration_sha256",registered_sha) == registered_sha
    m = dict(status="running", errors=0, states=count, started=previous.get("started",utc()),
             registration_sha256=registered_sha, model=backend.metadata)
    atomic(start,m)
    try:
        warm = backend.prepare("What is one plus two?")
        backend.generate_many([(warm,24,101093+i,True) for i in range(BATCH)])
        for path, group, ids, seed in paths(plan):
            if path.exists():
                prior = json.loads(path.read_text())
                assert prior["group"] == group and prior["seed"] == seed and prior["registration_sha256"] == registered_sha
                continue
            pairs = [(bank[q],seed) for q in ids]
            order = list(ARMS)
            random.Random(derived_seed(seed,str(group),data.NAME+"-order")).shuffle(order)
            arms = {}
            for name in order:
                start_arm = perf_counter()
                program = short.original if name=="original70" else candidate
                rows = program(backend,router,pairs)
                arms[name] = {"wall":perf_counter()-start_arm,"rows":rows}
            atomic(path,dict(group=group,seed=seed,order=order,arms=arms,registration_sha256=registered_sha))
            m["states"] += BATCH
            atomic(start,m)
            print(json.dumps(dict(stage=data.NAME,states=m["states"])),flush=True)
        m["status"] = "complete"
    except BaseException as exc:
        m.update(status="interrupted", errors=1, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        m["finished"] = utc()
        atomic(start,m)


def audit(plan):
    manifest_path = DEST/"manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"]=="complete" and manifest["states"]==2*data.COUNT and not manifest["errors"]
    cfg,_ = settings(data.ROOT/"controller.json")
    bank = {q.id:q for q in load_problems(cfg.data)[0]}
    t = np.empty((data.COUNT//BATCH,2,2,3))
    revisions, methods = Counter(), Counter()
    hashes = {}
    for path, group, ids, seed in paths(plan):
        batch = json.loads(path.read_text())
        assert batch["group"]==group and batch["seed"]==seed
        hashes[str(path)] = digest(path)
        for a,name in enumerate(ARMS):
            item = batch["arms"][name]
            rows = item["rows"]
            assert [r["problem_id"] for r in rows]==ids and all(r["seed"]==seed for r in rows)
            for row in rows:
                problem = bank[row["problem_id"]]
                if name=="candidate":
                    answer = row["accepted"]
                    methods[row["route"]]+=1
                    prior = row.get("verified_before_roundoff_guard")
                    if prior:
                        before = short.score(problem,prior)
                        after = short.score(problem,answer)
                        revisions.update(triggers=1,restored=int(after and not before),harmed=int(before and not after))
                else:
                    generated = row["raw"]["answer"]
                    answer = generated["text"] if generated else ""
                assert short.score(problem,answer)==row["correct"]
                assert sum(row["ledger"].values())==row["output_tokens"]>0
            t[group,SEEDS.index(seed),a] = [np.mean([r["correct"] for r in rows]),
                                           np.mean([r["output_tokens"] for r in rows]),item["wall"]/BATCH]
    assert np.isfinite(t).all()
    blocks = t.mean(axis=1)
    center = blocks.mean(axis=0)
    rng = np.random.default_rng(101099)
    bootstrap = blocks[rng.integers(len(blocks),size=(20000,len(blocks)))].mean(axis=1)
    out = dict(questions=len(bank),states=manifest["states"],seeds=list(SEEDS),routes=dict(methods),
        endpoints={arm:dict(zip(("accuracy","tokens","seconds"),row,strict=True))
                   for arm,row in zip(ARMS,center.tolist(),strict=True)},
        accuracy_delta=float(center[1,0]-center[0,0]),
        accuracy_ci95=np.quantile(bootstrap[:,1,0]-bootstrap[:,0,0],[.025,.975]).tolist(),
        seed_accuracy_changes=(t.mean(axis=0)[:,1,0]-t.mean(axis=0)[:,0,0]).tolist(),
        token_saving=float(1-center[1,1]/center[0,1]),wall_saving=float(1-center[1,2]/center[0,2]),
        roundoff_changes=dict(revisions),manifest_sha256=digest(manifest_path),batch_hashes=hashes)
    atomic(DEST/"AUDIT.json",out)
    print(json.dumps({k:v for k,v in out.items() if k!="batch_hashes"},indent=2))


def run(mode):
    plan = verify_inputs(REG,digest(REG))
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/"worker.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=="run" and not (DEST/"AUDIT.json").exists():
            collect(plan)
        audit(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","run","audit"))
    args=parser.parse_args()
    if args.mode=="register":
        register()
    else:
        run(args.mode)
