"""Frozen training-only backbone acquisition in three separate GPU processes.

Checkpoint each batch so a deadline cannot erase completed measurements.
The protocol and answer-free roster must be registered before execution.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.backbone_runtime import PROFILES, PinnedFrozenFeatures, PinnedVLLMBackend, profile_for
from scripts.run_repeated_pilot import check_deadline, collect_actions, features, hidden_hash, prefix_hash, prefixes
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_controller.pipeline import read_jsonl, write_json


def write_rows(path,rows):
    with path.open("x") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
        f.flush();os.fsync(f.fileno())


def contract(protocol_path):
    p=json.loads(protocol_path.read_text())
    require(p["training_only"] is True and p["validation_used"] is False,"Development only")
    for path,sha in p["source_sha256"].items():require(digest(path)==sha,"Changed registered source: "+path)
    require(digest(PROFILES)==p["profiles_sha256"],"Changed model profiles")
    require(digest(protocol_path.parent/"questions.jsonl")==p["questions_sha256"],"Changed roster")
    bank=read_jsonl(protocol_path.parent/"questions.jsonl")
    require(len(bank)==p["questions"] and len({r["id"] for r in bank})==len(bank),"Incomplete roster")
    require(all(set(r)=={"id","question"} for r in bank),"Only answer-free inputs may reach GPU")
    profile=profile_for(p["model_id"])
    require(profile["revision"]==p["revision"],"Changed model revision")
    require(p["caps"]==[128,256,384] and p["final_cap"]==4096 and p["repeats"]==4,"Unreviewed action protocol")
    return p,bank,profile


def run(protocol_path,output,stage,deadline):
    check_deadline(deadline);p,bank,profile=contract(protocol_path);started=time.time()
    if stage=="prefix":
        output.mkdir(parents=True,exist_ok=False)
        m=dict(status="running",purpose="training-only development, not confirmation",fixture_only=False,
            protocol_sha256=digest(protocol_path),source_commit=Path("SOURCE_COMMIT").read_text().strip(),
            training_ids=[r["id"] for r in bank],model_id=p["model_id"],revision=p["revision"],
            validation_used=False,evaluation_labels_read=False,started_epoch=started,stages={})
        write_json(output/"manifest.json",m)
    else:
        m=json.loads((output/"manifest.json").read_text())
        require(m["protocol_sha256"]==digest(protocol_path),"Changed acquisition protocol")
        require(m["source_commit"]==Path("SOURCE_COMMIT").read_text().strip(),"Changed stage source")
        require(stage not in m["stages"] and "prefix" in m["stages"],"Wrong stage order")
        require(digest(output/"prefixes.jsonl")==m["prefixes_sha256"],"Changed prefixes")
        rows=read_jsonl(output/"prefixes.jsonl")
        require([r["id"] for r in rows]==m["training_ids"],"Changed prefix order")
        require(all(prefix_hash(r)==r["prefix_sha256"] for r in rows),"Changed prefix tokens")
        if stage=="outcomes":
            require("features" in m["stages"] and digest(output/"hidden.npy")==m["hidden_sha256"],"Missing or changed features")
    try:
        if stage=="features":
            extractor=PinnedFrozenFeatures(p["model_id"],p["revision"])
            hidden,timing=features(extractor,rows)
            require(hidden.shape==(len(bank),profile["hidden_size"]) and np.isfinite(hidden).all(),"Invalid hidden state")
            np.save(output/"hidden.npy",hidden);write_json(output/"feature-timing.json",timing)
            m.update(hidden_sha256=digest(output/"hidden.npy"),hidden_array_sha256=hidden_hash(hidden),feature_model=extractor.metadata)
        else:
            backend=PinnedVLLMBackend(ModelConfig(id=p["model_id"],revision=p["revision"],device="cuda",dtype="float16",local_files_only=True),SamplingConfig(**p["sampling"]))
            check_deadline(deadline)
            if stage=="prefix":
                rows=prefixes(backend,bank);write_rows(output/"prefixes.jsonl",rows)
                m.update(prefixes_sha256=digest(output/"prefixes.jsonl"),backend=backend.metadata)
            else:
                require(backend.metadata==m["backend"],"Changed backend across stages")
                batch_dir=output/"batches";batch_dir.mkdir(exist_ok=True)
                for offset in range(0,len(rows),8):
                    check_deadline(deadline)
                    target=batch_dir/f"{offset:04d}.jsonl";receipt=batch_dir/f"{offset:04d}.receipt.json"
                    if target.exists():
                        saved=json.loads(receipt.read_text())
                        require(saved["sha256"]==digest(target) and saved["protocol_sha256"]==digest(protocol_path),"Changed completed batch")
                        continue
                    batch=rows[offset:offset+8]
                    seal=dict(offset=offset,ids=[r["id"] for r in batch],prefix_sha256=[r["prefix_sha256"] for r in batch],
                        protocol_sha256=digest(protocol_path),hidden_sha256=m["hidden_sha256"],sealed_epoch=time.time(),
                        purpose="Counterfactual training actions; no selected-policy evaluation")
                    seal_path=batch_dir/f"{offset:04d}.seal.json"
                    if not seal_path.exists():write_json(seal_path,seal)
                    for row in batch:row["outcomes_started_epoch"]=time.time()
                    timings=[];collect_actions(backend,batch,p["repeats"],deadline,timings)
                    write_rows(target,batch)
                    write_json(receipt,dict(sha256=digest(target),seal_sha256=digest(seal_path),
                        protocol_sha256=digest(protocol_path),timings=timings,finished_epoch=time.time()))
                    write_json(output/"progress.json",dict(questions=min(offset+8,len(rows)),total=len(rows),stage=stage,updated_epoch=time.time()))
                completed=[r for path in sorted(batch_dir.glob("*.jsonl")) for r in read_jsonl(path)]
                require([r["id"] for r in completed]==m["training_ids"],"Incomplete batches")
                write_rows(output/"train.jsonl",completed)
                m.update(train_sha256=digest(output/"train.jsonl"),full_generated_tokens=sum(a["full_generated_tokens"] for r in completed for rep in r["rollouts"] for a in rep if not a.get("aliased_stop")))
        m["stages"][stage]=dict(started_epoch=started,finished_epoch=time.time(),wall_s=time.time()-started)
        m["status"]="complete_training_acquisition" if stage=="outcomes" else "awaiting_next_process"
    except BaseException as e:
        m.update(status="interrupted",error=f"{type(e).__name__}: {e}");raise
    finally:
        m["updated_epoch"]=time.time();write_json(output/"manifest.json",m)
    return m


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--protocol",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    a.add_argument("--stage",choices=["prefix","features","outcomes"],required=True);a.add_argument("--deadline-epoch",type=float,required=True)
    args=a.parse_args();print(json.dumps(run(args.protocol,args.output,args.stage,args.deadline_epoch),indent=2))
