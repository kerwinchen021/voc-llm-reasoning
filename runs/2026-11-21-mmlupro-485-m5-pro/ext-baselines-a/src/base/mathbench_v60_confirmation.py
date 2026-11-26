"""Run the unchanged v60 endpoint on the untouched MathBench transfer cohort."""

from collections import defaultdict
import fcntl
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import portable_voc

RESERVED = Path("research/stochastic_voc/mathbench-english-scalar-v1")
ROOT = RESERVED.with_name("mathbench-v60-confirm")
REG = ROOT / "REGISTRATION.json"
SOURCE = portable_voc.MATH
SEEDS = (103211, 103231)
ARMS = ("original70", "v60")
BATCH = 8


def register():
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc

    if ROOT.exists():
        raise FileExistsError(ROOT)
    exposure_path = RESERVED / "EXPOSURE_AUDIT.json"
    exposure = json.loads(exposure_path.read_text())
    raw = RESERVED / "cohort257.jsonl"
    if exposure["model_run"] or portable_voc.hash_file(raw) != exposure["cohort_sha256"]:
        raise ValueError("The reserved cohort is not the untouched registered set")
    published = Path("outputs/pinned-mathbench-v01/mathbench_v1.zip")
    if portable_voc.hash_file(published) != exposure["source_sha256"][str(published)]:
        raise ValueError("Pinned author data mismatch")
    policy = json.loads(v60.FROZEN.read_text())
    if policy["arm"] != "greedy" or policy["temperature"] != 0. or policy["bounded_restart"]:
        raise ValueError("Unexpected frozen v60 selection")
    original = portable_voc.verify_inputs(SOURCE, portable_voc.hash_file(SOURCE))["original"]
    source_records = [json.loads(line) for line in raw.read_text().splitlines()]
    ids = [r["id"] for r in source_records]
    assert len(ids) == len(set(ids)) == exposure["questions"] == 257
    assert set(ids).isdisjoint(policy["development_ids"])

    ROOT.mkdir()
    cohort = ROOT / raw.name
    cohort.write_bytes(raw.read_bytes())
    cfg = SOURCE.with_name("run.json")
    run = json.loads(cfg.read_text())
    run.update(name=ROOT.name, seeds=SEEDS)
    run["data"]["path"] = cohort.name
    (ROOT / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    ctl = SOURCE.with_name("controller.json")
    (ROOT / "controller.json").write_bytes(ctl.read_bytes())
    dependencies = [
        cohort, exposure_path, published, v60.FROZEN, Path(v60.__file__),
        Path(v60.short.__file__), Path(v60.gate.__file__), Path(original["path"]),
        Path(__file__).name, ROOT / "run.json", ROOT / "controller.json",
        Path("work/short-path-mlx.py"), Path("work/p12-mlx-backend.py"),
    ]
    plan = {
        "created": utc(), "original": original, "ids": ids, "seeds": SEEDS,
        "arms": ARMS, "phase": v60.short.finalize.JOB + "-" + v60.short.p13.JOB + "-v19-answer",
        "locked_v60_arm": policy["arm"], "hypothesis": "The published unchanged v60 policy transfers to untouched MathBench numerical questions.",
        "test": "All 257 reserved questions. Input tokens are physically submitted token IDs. Time is batch wall time randomized within each pair. Report aggregate and both seeds plus the authored question formats separately.",
        "target": "Accuracy at least +0.10 percentage points per seed and generated tokens at least 50% lower in aggregate; report per-seed costs as well.",
        "sha256": {str(p): portable_voc.hash_file(Path(p)) for p in dependencies},
    }
    REG.write_text(json.dumps(plan, indent=2) + "\n")
    print("Locked fresh 257-question MathBench test", portable_voc.hash_file(REG))


def collect(out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from stochastic_voc.budget_online import utc
    from voc_baseline.inference import derived_seed

    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG, lock)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    (out / "batches").mkdir(exist_ok=True)
    with (out / "worker.lock").open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        backend, router, bank = v60.gate.backend_for(REG, plan)
        assert set(plan["ids"]) == set(bank)
        info = base.read(manifest) if manifest.exists() else {"started": utc(), "registration": lock}
        assert info["registration"] == lock
        info.update(status="running", errors=0, states=0, target=2*len(bank), model=backend.metadata)
        base.atomic(manifest, info)
        warm = backend.prepare("What is two plus three?")
        try:
            backend.generate_many([(warm, 24, 103221+i, True) for i in range(BATCH)])
            for pos in range(0, len(bank), BATCH):
                ids = plan["ids"][pos:pos+BATCH]
                for seed in plan["seeds"]:
                    dest = out / "batches" / f"{pos//BATCH:03}-{seed}.json"
                    if not dest.exists():
                        pairs = [(bank[q], seed) for q in ids]
                        order = list(ARMS)
                        random.Random(derived_seed(seed, ",".join(ids), ROOT.name)).shuffle(order)
                        arms = {}
                        for arm in order:
                            meter = RequestLedger(backend)
                            start = perf_counter()
                            if arm == ARMS[0]:
                                rows = v60.short.original(meter, router, pairs)
                            else:
                                states = v60.checkpoint(meter, pairs, 64)
                                answers = v60.decode(meter, pairs, states, 0., v60.FIRST_CAP, plan["phase"])
                                rows = v60.candidate(meter, router, pairs, states, answers, plan["locked_v60_arm"])
                            wall = perf_counter() - start
                            assert sum(r["output_tokens"] for r in rows) == meter.generated
                            arms[arm] = dict(rows=rows, generated=meter.generated, submitted=meter.submitted, wall=wall)
                        base.atomic(dest, dict(ids=ids, seed=seed, order=order, arms=arms, registration=lock))
                    saved = base.read(dest)
                    assert (saved["ids"], saved["seed"], saved["registration"]) == (ids, seed, lock)
                    info["states"] += len(ids)
                    base.atomic(manifest, info)
                    print(json.dumps({k: info[k] for k in ("states", "target", "errors")}), flush=True)
            info["status"] = "complete"
            info.pop("error", None)
        except BaseException as exc:
            info.update(status="interrupted", errors=1, error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            info["updated"] = utc()
            base.atomic(manifest, info)
    audit(out)


def audit(out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc import mmlupro_numeric_control_online as base
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    plan = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    manifest = base.read(out / "manifest.json")
    assert manifest["status"] == "complete" and manifest["errors"] == 0
    assert manifest["states"] == manifest["target"] == 514
    cfg, _ = settings(ROOT / "controller.json")
    bank = {q.id: q for q in load_problems(cfg.data)[0]}
    source = {r["id"]: r["author_format"] for r in map(json.loads, (ROOT/"cohort257.jsonl").read_text().splitlines())}
    totals = defaultdict(lambda: np.zeros(5))
    formats = defaultdict(lambda: [0,0])
    hashes = {}
    block = []
    for idx in range(0, len(plan["ids"]), BATCH):
        ids = plan["ids"][idx:idx+BATCH]
        pack = []
        for seed in SEEDS:
            path = out/"batches"/f"{idx//BATCH:03}-{seed}.json"
            hashes[path.name] = portable_voc.hash_file(path)
            saved = base.read(path)
            assert (saved["ids"], saved["seed"], saved["registration"]) == (ids, seed, manifest["registration"])
            paired = []
            for arm in ARMS:
                data = saved["arms"][arm]
                hits = 0
                for q, row in zip(ids, data["rows"], strict=True):
                    assert (row["problem_id"], row["seed"]) == (q, seed)
                    if arm == "original70":
                        hit, _ = base.parent.regrade(row, bank[q])
                    else:
                        hit = int(v60.short.score(bank[q], row["accepted"]))
                        assert hit == row["correct"] and sum(row["ledger"].values()) == row["output_tokens"]
                    hits += hit
                    f = formats[seed, arm, source[q]]
                    f[0] += hit
                    f[1] += 1
                assert sum(r["output_tokens"] for r in data["rows"]) == data["generated"]
                counts = [len(ids), hits, data["generated"], data["submitted"], data["wall"]]
                totals[seed, arm] += counts
                paired.append(counts)
            pack.append(paired)
        block.append(pack)

    def by_seed(values):
        n, hit, gen, submitted, time = values
        return dict(correct=int(hit), questions=int(n), accuracy_pct=100*hit/n,
                    generated_per_question=gen/n, total_tokens_per_question=(submitted+gen)/n,
                    seconds_per_question=time/n)

    metrics = {s: {a: by_seed(totals[s,a]) for a in ARMS} for s in SEEDS}
    delta = {s:100*(totals[s,"v60"][1]-totals[s,"original70"][1])/len(bank) for s in SEEDS}
    a, b = (sum((totals[s,a] for s in SEEDS), start=np.zeros(5)) for a in ARMS)
    generated = 100*(1-b[2]/a[2])
    groups = np.array(block)
    sampled = np.random.default_rng(103237).integers(len(groups), size=(20000,len(groups)))
    trial = groups[sampled].sum(axis=(1,2))
    trial_hit = 100*(trial[:,1,1]-trial[:,0,1])/trial[:,0,0]
    result = {
        "by_seed": metrics, "accuracy_delta_pp_by_seed": delta,
        "pooled_accuracy_delta_pp": 100*(b[1]-a[1])/a[0],
        "pooled_paired_accuracy_delta_ci95_pp": np.quantile(trial_hit,[.025,.975]).tolist(),
        "pooled_generated_saving_pct": generated,
        "pooled_total_token_saving_pct": 100*(1-(b[2]+b[3])/(a[2]+a[3])),
        "pooled_time_saving_pct": 100*(1-b[4]/a[4]),
        "met_both_goals": all(d>=.1 for d in delta.values()) and generated>=50,
        "by_format_correct_and_questions": {"|".join(map(str,k)):v for k,v in formats.items()},
        "batches": hashes,
    }
    base.atomic(out/"AUDIT.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="batches"}, indent=2))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "register":
        register()
    elif command == "run":
        collect(Path(sys.argv[2]))
    elif command == "audit":
        audit(Path(sys.argv[2]))
    else:
        raise ValueError(command)
