"""Training-only objective/representation screen with audited immutable input."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_model import arrays
from scripts.signal_scale_design import BANK
from scripts.signal_scale_model import choices, metrics
from scripts.text_signal_model import direct_targets, fit, predict, select
from voc_controller.pipeline import read_jsonl, write_json


def run(source, prior_audit, protocol_path, output):
    require(not output.exists(), "Preserve earlier diagnostics")
    start = time.perf_counter(); protocol = json.loads(protocol_path.read_text())
    for name, sha in protocol["source_sha256"].items():
        require(digest(name) == sha, "Changed frozen source: " + name)
    receipt = json.loads(prior_audit.read_text())
    require(receipt["validation_used"] is False and receipt["audit_passed_utc"], "Missing training seal audit")
    for name, sha in receipt["training_source_sha256"].items():
        require(digest(source / name) == sha, "Changed audited training data")
    require(digest(BANK / "train.jsonl") == protocol["training_bank_sha256"], "Changed training bank")
    rows = read_jsonl(source / "train.jsonl"); bank = read_jsonl(BANK / "train.jsonl")
    require([r["id"] for r in rows] == [r["id"] for r in bank], "Different training roster")
    hidden = np.load(source / "train-hidden.npy", allow_pickle=False)
    correct, tokens = arrays(rows, {r["id"]:r["answer"] for r in bank})
    target = direct_targets(correct, tokens); price = protocol["fixed_price"]
    predictions = {name:(np.zeros((len(rows), 3)), np.zeros((len(rows), 3))) for name in ("selected", "constant")}
    folds = []; constant = dict(mode="constant", alpha=0.)
    for f, (train, hold) in enumerate(KFold(6, shuffle=True, random_state=20261115).split(rows)):
        subset = [rows[i] for i in train]
        candidate, scores = select(subset, hidden[train], correct[train], tokens[train], protocol["candidates"], 20261116+f, 4, price)
        for name, c in (("selected", candidate), ("constant", constant)):
            head = fit(subset, hidden[train], target[train], c)
            g, t = predict(head, [rows[i] for i in hold], hidden[hold])
            predictions[name][0][hold] = g; predictions[name][1][hold] = t
        folds.append(dict(fold=f, chosen=candidate, candidates=scores,
            train_ids=[rows[i]["id"] for i in train], hold_ids=[rows[i]["id"] for i in hold]))
        print(json.dumps(dict(fold=f, chosen=candidate)), flush=True)
    cv = {name:metrics(correct, tokens, g, t, choices(g, t, rows, price), price) for name,(g,t) in predictions.items()}
    candidate, scores = select(rows, hidden, correct, tokens, protocol["candidates"], 20261115, 6, price)
    head = fit(rows, hidden, target, candidate)
    improve = 1 - cv["selected"]["gain_mse"] / cv["constant"]["gain_mse"]
    delta = cv["selected"]["utility"] - cv["constant"]["utility"]
    output.mkdir(parents=True)
    joblib.dump(head, output / "model.joblib", compress=3)
    report = dict(status="training_only_development", validation_used=False,
        protocol_sha256=digest(protocol_path), training_source_sha256=receipt["training_source_sha256"],
        prior_audit_sha256=digest(prior_audit), training_ids=[r["id"] for r in rows],
        chosen=candidate, candidates=scores, cv=cv, folds=folds,
        cv_relative_gain_mse_improvement=improve, cv_utility_delta=delta,
        training_gate_passed=bool(improve >= .05 and delta > 0),
        model_sha256=digest(output / "model.joblib"),
        interpretation=protocol["interpretation"], total_s=time.perf_counter()-start,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        versions={p:version(p) for p in ("numpy", "scikit-learn", "scipy", "joblib")})
    write_json(output / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "prior-audit", "protocol-path", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(); d = run(a.source, a.prior_audit, a.protocol_path, a.output)
    print(json.dumps({k:d[k] for k in ("chosen", "cv_relative_gain_mse_improvement", "cv_utility_delta", "training_gate_passed", "total_s")}, indent=2))
