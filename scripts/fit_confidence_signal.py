"""Reuse audited training actions; never open validation outputs or answers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.confidence_signal_model import confidence_features, train
from scripts.signal_scale_design import BANK, COUNTS, validate_bank
from voc_controller.pipeline import read_jsonl, write_json

PROTOCOL = Path("artifacts/confidence-signal-preparation-20261114/PROTOCOL.json")


def run(source, prior_training_audit, head_directory, output):
    require(not output.exists(), "Preserve earlier training diagnostics")
    started = time.perf_counter(); validate_bank()
    protocol = json.loads(PROTOCOL.read_text())
    for name,sha in protocol["source_sha256"].items():
        require(digest(name) == sha, "Changed prospective training code: " + name)
    require(digest(BANK / "train.jsonl") == protocol["training_bank_sha256"], "Changed training bank")
    prior = json.loads(prior_training_audit.read_text())
    require(prior["status"] == "training_only" and prior["validation_used"] is False and prior["audit_passed_utc"], "Missing earlier training seal audit")
    for name,sha in prior["training_source_sha256"].items():
        require(digest(source / name) == sha, "Changed audited training artifact")
    rows = read_jsonl(source / "train.jsonl"); bank = read_jsonl(BANK / "train.jsonl")
    require(len(rows) == COUNTS["train"] and [r["id"] for r in rows] == [r["id"] for r in bank], "Wrong training roster")
    hidden = np.load(source / "train-hidden.npy", allow_pickle=False)
    extra, timing = confidence_features(rows, hidden, head_directory)
    model = train(rows, hidden, {r["id"]:r["answer"] for r in bank}, protocol, extra)
    output.mkdir(parents=True)
    np.save(output / "confidence.npy", extra, allow_pickle=False)
    write_json(output / "model.json", model)
    report = {k:v for k,v in model.items() if k != "heads"}
    report.update(protocol_sha256=digest(PROTOCOL), model_sha256=digest(output / "model.json"),
        features_sha256=digest(output / "confidence.npy"), feature_timing=timing,
        prior_training_audit_sha256=digest(prior_training_audit),
        training_source_sha256=prior["training_source_sha256"],
        total_s=time.perf_counter()-started, finished_utc=datetime.now(timezone.utc).isoformat(),
        versions={p:version(p) for p in ("numpy", "scikit-learn", "scipy")})
    write_json(output / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for name in ("source", "prior-training-audit", "head-directory", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args=p.parse_args()
    result=run(args.source,args.prior_training_audit,args.head_directory,args.output)
    print(json.dumps({k:result[k] for k in ("status", "chosen", "cv_relative_gain_mse_improvement", "cv_utility_delta", "training_gate_passed")}, indent=2))
