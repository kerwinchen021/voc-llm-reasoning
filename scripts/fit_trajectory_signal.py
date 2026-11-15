"""Audit exact-prefix feature extraction before reading training answers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_model import arrays
from scripts.signal_scale_design import BANK
from scripts.trajectory_signal_model import train
from voc_controller.pipeline import read_jsonl, write_json


def run(source, prior_audit, feature_directory, protocol_path, output):
    require(not output.exists(), "Preserve earlier diagnostics")
    started=time.perf_counter(); protocol=json.loads(protocol_path.read_text())
    for name,sha in protocol["source_sha256"].items():
        require(digest(name)==sha,"Changed registered source: "+name)
    receipt=json.loads(prior_audit.read_text())
    require(receipt["validation_used"] is False and receipt["audit_passed_utc"],"Missing training audit")
    for name,sha in receipt["training_source_sha256"].items():
        require(digest(source/name)==sha,"Changed audited training source")
    manifest=json.loads((feature_directory/"manifest.json").read_text())
    require(manifest["status"]=="complete" and manifest["validation_used"] is False,"Incomplete feature extraction")
    require(manifest["protocol_sha256"]==digest(protocol_path),"Different extraction protocol")
    require(manifest["prefix_input_sha256"]==protocol["prefix_input_sha256"],"Different extraction input")
    require(manifest["features_sha256"]==digest(feature_directory/"features.npy"),"Changed feature array")
    require(manifest["blocks"]==["last","mean","half_change","middle_mean","layer_change"],"Wrong feature ordering")
    rows=read_jsonl(source/"train.jsonl")
    require(manifest["ids"]==[r["id"] for r in rows],"Different training order")
    features=np.load(feature_directory/"features.npy",allow_pickle=False)
    original=np.load(source/"train-hidden.npy",allow_pickle=False)
    require(features.shape==(512,5,1024) and np.isfinite(features).all(),"Invalid features")
    error=float(np.max(np.abs(features[:,0,:]-original)))
    require(np.allclose(features[:,0,:],original,rtol=1e-3,atol=2e-3),"Last-token replay mismatch")
    require(digest(BANK/"train.jsonl")==protocol["training_bank_sha256"],"Changed training answers")
    audit_utc=datetime.now(timezone.utc).isoformat()
    bank=read_jsonl(BANK/"train.jsonl")
    require([r["id"] for r in bank]==[r["id"] for r in rows],"Different bank")
    correct,tokens=arrays(rows,{r["id"]:r["answer"] for r in bank})
    model=train(rows,features,correct,tokens,protocol);output.mkdir(parents=True)
    write_json(output/"model.json",model)
    report={k:v for k,v in model.items() if k!="head"}
    report.update(status="training_only_development",audit_passed_utc=audit_utc,
        feature_manifest_sha256=digest(feature_directory/"manifest.json"),
        training_source_sha256=receipt["training_source_sha256"],
        last_token_replay_max_absolute_error=error,protocol_sha256=digest(protocol_path),
        model_sha256=digest(output/"model.json"),total_s=time.perf_counter()-started,
        finished_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/"DIAGNOSTIC.json",report);return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("source","prior-audit","feature-directory","protocol-path","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args();d=run(a.source,a.prior_audit,a.feature_directory,a.protocol_path,a.output)
    print(json.dumps({k:d[k] for k in ("chosen","cv_relative_gain_mse_improvement","cv_utility_delta","training_gate_passed")},indent=2))
