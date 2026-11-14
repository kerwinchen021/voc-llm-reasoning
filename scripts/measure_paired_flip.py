"""Collect validation branches, seal thresholds, then serve fresh unlabeled questions."""
import argparse
import os
import time
import json
from pathlib import Path

from scripts.audit_compare_study import digest, require
from scripts.measure_quality_speed import make_backend, OUTPUT, WARMUP
from scripts.measure_sequential_stopping import collect_batch, sample_seed
from scripts.paired_flip_stopping import (BANK, STUDY, PREVIOUS, VAL_N, TEST_N, ANCHOR, FIX384,
                                        decider, read, select)
from scripts.sequential_stopping import LEVELS, MAX_ANSWER, MODEL_ID, REVISION
from voc_controller.pipeline import read_jsonl, write_json


def test_names(lock):
    return sorted(set(lock["menus"]["voc"]+lock["menus"]["baseline"]+[ANCHOR,FIX384]))


def run():
    reg=read(BANK/"manifest.json")
    for f,key in ((STUDY/"heads.json","heads_sha256"),(PREVIOUS/"heads.json","old_heads_sha256"),
                  (BANK/"validation.jsonl","validation_sha256"),(BANK/"test.jsonl","test_sha256")):
        require(digest(f)==reg[key],"Frozen input changed")
    model=read(STUDY/"heads.json")
    old=read(PREVIOUS/"heads.json")
    val=read_jsonl(BANK/"validation.jsonl")
    test=read_jsonl(BANK/"test.jsonl")
    warm=read_jsonl(WARMUP)
    require(len(val)==VAL_N and len(test)==TEST_N and all(set(q)=={"id","question"} for q in test),"Changed banks")
    ids=model["training_ids"]+[r["id"] for r in val+test+warm]
    require(len(set(ids))==len(ids),"Overlapping cohorts")
    start=time.perf_counter()
    backend,configuration=make_backend("eager")
    actual=configuration["actual"]
    require(not backend.fixture_only and actual["enforce_eager"] and actual["cudagraph_mode"]=="NONE" and not actual["cache"]
            and backend.metadata["model_id"]==MODEL_ID and backend.metadata["resolved_revision"]==REVISION,
            "Different eager solver")
    out=OUTPUT/"flip"
    out.mkdir(parents=True,exist_ok=False)
    backend.generate_many([(backend.prepare(q["question"]),128,sample_seed(q["id"],128,"reason"),True) for q in warm])
    manifest=dict(source=Path("SOURCE_COMMIT").read_text().strip(),status="running",settings=actual,backend=backend.metadata,
                  seed=42,batch=8,levels=LEVELS,final_cap=MAX_ANSWER,eos_ids=backend.eos_ids,think_end=backend.think_end,
                  sampling=dict(temperature=backend.sampling.temperature,top_p=backend.sampling.top_p,top_k=backend.sampling.top_k),
                  register_sha256=digest(BANK/"manifest.json"),load_and_warmup_s=time.perf_counter()-start)
    write_json(out/"manifest.json",manifest)
    runner=decider(model,old)
    names=None
    with (out/"decisions.jsonl").open("x") as seals:
        def save(row):
            seals.write(json.dumps(row)+"\n")
            seals.flush()
        for label,bank in (("validation",val),("test",test)):
            if label=="test":
                require(names and digest(out/"validation-lock.json")==manifest["validation_lock_sha256"],
                        "Test cannot begin before validation choices are sealed")
            with (out/(label+".jsonl")).open("x") as f:
                for i in range(0,len(bank),8):
                    require(time.time()<int(os.environ["VOC_DEADLINE_EPOCH"])-175,"Protected study deadline")
                    rows=collect_batch(backend,bank[i:i+8],seal=save,policy_names=names,
                                       decide=runner if label=="test" else None)
                    for row in rows:
                        f.write(json.dumps(row)+"\n")
                    f.flush()
                    write_json(OUTPUT/"progress.json",dict(phase=label,questions=i+len(rows),of=len(bank)))
            if label=="validation":
                lock=select(read_jsonl(out/"validation.jsonl"),{r["id"]:r["answer"] for r in val},model,old)
                write_json(out/"validation-lock.json",lock)
                names=test_names(lock)
                manifest.update(validation_lock_sha256=digest(out/"validation-lock.json"),
                                lock_utc_epoch=time.time(),selected_names=names)
                write_json(out/"manifest.json",manifest)
                write_json(OUTPUT/"progress.json",dict(phase="thresholds_locked",primary=lock["primary_384"],
                        selected_voc=len(lock["menus"]["voc"]),selected_baseline=len(lock["menus"]["baseline"]),
                        lock_sha256=manifest["validation_lock_sha256"]))
    manifest.update(status="complete",total_seconds=time.perf_counter()-start)
    write_json(out/"manifest.json",manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["flip"])
    parser.parse_args()
    run()
