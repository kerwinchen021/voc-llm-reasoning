"""Acquire the fresh development bank, lock training, seal validation decisions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.run_repeated_pilot import check_deadline, prefixes, features, hidden_hash, collect_actions
from scripts.signal_scale_design import BANK, COUNTS, REPEATS, validate_bank
from scripts.signal_scale_model import train, decisions
from scripts.semantic_features import FrozenFeatures
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_controller.pipeline import read_jsonl, write_json


def run(output,deadline):
    from voc_baseline.vllm_backend import VLLMBackend
    spec=validate_bank(); output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    manifest=dict(status="initializing",registered_sha256=digest(BANK/"manifest.json"),config=spec,
                  source_commit=Path("SOURCE_COMMIT").read_text().strip(),started_epoch=time.time(),deadline_epoch=deadline,
                  instance_id=os.environ.get("CONTAINER_ID"),fixture_only=False,
                  validation_answers_shipped=False,timing_scope="Counterfactual acquisition; not deployed latency")
    write_json(output/"manifest.json",manifest)
    try:
        backend=VLLMBackend(ModelConfig(id=spec["model"],revision=spec["revision"],device="cuda",dtype="float16",local_files_only=True),SamplingConfig(**spec["sampling"]))
        actual=backend.engine.llm_engine.vllm_config
        require(actual.model_config.enforce_eager and not actual.cache_config.enable_prefix_caching and
                str(actual.compilation_config.cudagraph_mode)=="NONE", "Changed execution mode")
        require(backend.metadata["resolved_revision"]==spec["revision"] and not backend.fixture_only,"Changed solver")
        extractor=FrozenFeatures();model=None
        manifest.update(status="running",backend=backend.metadata,feature_model=extractor.metadata,load_s=time.perf_counter()-started)
        write_json(output/"manifest.json",manifest)
        for role,n in COUNTS.items():
            bank=read_jsonl(BANK/(role+".jsonl"));all_rows=[];all_hidden=[]
            with (output/(role+".jsonl")).open("x") as stream,(output/(role+"-seals.jsonl")).open("x") as seals:
                for offset in range(0,n,spec["batch_size"]):
                    check_deadline(deadline)
                    rows=prefixes(backend,bank[offset:offset+spec["batch_size"]]);hidden,feature_timing=features(extractor,rows)
                    seal=dict(role=role,offset=offset,ids=[r["id"] for r in rows],prefix_sha256=[r["prefix_sha256"] for r in rows],
                              hidden_sha256=hidden_hash(hidden),feature_timing=feature_timing,sealed_epoch=time.time())
                    if role=="validation":
                        require(model is not None and digest(output/"model.json")==manifest["model_sha256"],"Validation before model lock")
                        seal.update(decisions=decisions(model,rows,hidden),model_sha256=manifest["model_sha256"])
                    seals.write(json.dumps(seal)+"\n");seals.flush();os.fsync(seals.fileno())
                    batch_log=[];outcomes_started=time.time()
                    for row in rows:row["outcomes_started_epoch"]=outcomes_started
                    collect_actions(backend,rows,REPEATS[role],deadline,batch_log)
                    for row in rows:stream.write(json.dumps(row)+"\n")
                    stream.flush();os.fsync(stream.fileno())
                    all_rows.extend(rows);all_hidden.extend(hidden)
                    np.save(output/(role+"-hidden.npy"),np.asarray(all_hidden,dtype=np.float32))
                    with (output/"batch-timings.jsonl").open("a") as times:
                        for event in batch_log:times.write(json.dumps(dict(role=role,offset=offset,**event))+"\n")
                    progress=dict(role=role,questions=len(all_rows),total=n,elapsed_s=time.perf_counter()-started)
                    write_json(output/"progress.json",progress);print(json.dumps(progress),flush=True)
                if role=="train":
                    model=train(all_rows,np.asarray(all_hidden),{r["id"]:r["answer"] for r in bank},spec)
                    write_json(output/"model.json",model)
                    manifest.update(model_sha256=digest(output/"model.json"),model_frozen_epoch=time.time(),training_gate_passed=model["training_gate_passed"])
                for suffix,key in ((".jsonl","sha256"),("-hidden.npy","hidden_sha256"),("-seals.jsonl","seals_sha256")):
                    manifest[role+"_"+key]=digest(output/(role+suffix))
                write_json(output/"manifest.json",manifest)
        manifest["status"]="complete"
    except BaseException as exc:
        manifest.update(status="interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(total_s=time.perf_counter()-started,finished_epoch=time.time())
        write_json(output/"manifest.json",manifest)
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);p.add_argument("--deadline-epoch",type=float,required=True)
    a=p.parse_args();run(a.output,a.deadline_epoch)
