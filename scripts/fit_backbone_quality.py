"""Nested, training-only quality/cost development for a pinned backbone.

The acquisition and fitting contracts must be registered before GPU outcomes.
An operational development gate permits fresh validation, never confirmation.
"""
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
from scripts.fit_quality_constrained import deploy, select, values
from scripts.repeated_pilot_model import numeric
from scripts.run_backbone_development import contract
from voc_controller.pipeline import read_jsonl, write_json


def load_inputs(protocol_path, source, audit_dir):
    p = json.loads(protocol_path.read_text())
    require(p["training_only"] is True and p["validation_used"] is False, "Development only")
    for path, sha in p["source_sha256"].items():
        require(digest(path) == sha, "Changed fitting source: " + path)
    acquisition_path = protocol_path.parent / "PROTOCOL.json"
    require(digest(acquisition_path) == p["acquisition_protocol_sha256"], "Changed acquisition contract")
    acquisition, roster, profile = contract(acquisition_path)
    manifest = json.loads((source / "manifest.json").read_text())
    audit = json.loads((audit_dir / "AUDIT.json").read_text())
    require(manifest["status"] == "complete_training_acquisition", "Incomplete acquisition")
    require(audit["status"] == "audited_training_only" and audit["audit_passed_utc"], "Audit required")
    require(audit["validation_used"] is False and audit["fixture_only"] is False, "Wrong data role")
    require(audit["protocol_sha256"] == manifest["protocol_sha256"] == digest(acquisition_path), "Wrong protocol")
    require(audit["manifest_sha256"] == digest(source / "manifest.json"), "Changed acquisition manifest")
    require(audit["training_arrays_sha256"] == digest(audit_dir / "training-arrays.npz"), "Changed audited arrays")
    require(manifest["train_sha256"] == digest(source / "train.jsonl"), "Changed training records")
    require(datetime.fromisoformat(p["registered_utc"]).timestamp() <= manifest["started_epoch"],
            "Fitting protocol must precede acquisition")
    rows = read_jsonl(source / "train.jsonl")
    ids = [r["id"] for r in rows]
    require(ids == [r["id"] for r in roster] == audit["training_ids"] == manifest["training_ids"], "Wrong roster")
    require(len(rows) == p["training_questions"] == acquisition["questions"], "Incomplete question set")
    with np.load(audit_dir / "training-arrays.npz", allow_pickle=False) as f:
        correct, tokens, hidden = (f[k].copy() for k in ("correct", "tokens", "hidden"))
    require(correct.shape == tokens.shape == (len(rows), acquisition["repeats"], 3), "Incomplete paired data")
    require(hidden.shape == (len(rows), profile["hidden_size"]), "Wrong backbone features")
    require(np.isin(correct, [0, 1]).all() and np.isfinite(tokens).all() and (tokens > 0).all(), "Invalid outcomes")
    require(np.isfinite(hidden).all(), "Invalid hidden features")
    require(all(c["representation"] in ("constant", "numeric", "last") for c in p["candidates"]), "Unavailable representation")
    x = numeric(rows)
    require(np.isfinite(x).all(), "Invalid numeric features")
    return p, rows, x, hidden[:, None, :], correct, tokens, audit


def nested_fit(p, rows, x, features, correct, tokens):
    """Hold out whole questions, including all repeats, at every nesting level."""
    y = np.column_stack((correct.mean(1)[:, 1:] - correct.mean(1)[:, :1], tokens.mean(1) / 1024))
    terminal = np.array([r["prefix_finish"] != "length" for r in rows])
    choices = {k: np.full(len(rows), -1, dtype=int) for k in ("selected", "quality", "fixed")}
    folds = []
    for fold, (train, hold) in enumerate(KFold(p["outer_folds"], shuffle=True, random_state=p["seed"]).split(x)):
        require(not set(train) & set(hold), "Outer leakage")
        decision = select(x[train], features[train], y[train], correct[train], tokens[train],
                          terminal[train], p, p["seed"] + fold + 1, p["inner_folds"])
        for name in choices:
            a, _ = deploy(decision[name], x[train], features[train], y[train], x[hold], features[hold], terminal[hold], p)
            choices[name][hold] = a
        folds.append(dict(fold=fold, train_ids=[rows[i]["id"] for i in train],
                          hold_ids=[rows[i]["id"] for i in hold], **decision))
        print(json.dumps(dict(fold=fold, feasible=decision["feasible"], selected=decision["selected"]["key"])), flush=True)
    require(all((a >= 0).all() for a in choices.values()), "Missing held-out decisions")
    measured = {k: values(correct, tokens, a) for k, a in choices.items()}
    boot = np.random.default_rng(p["seed"]).integers(0, len(rows), (p["bootstrap_samples"], len(rows)))
    comparisons = {}
    for name in ("quality", "fixed"):
        delta = measured["selected"] - measured[name]
        samples = delta[boot].mean(1) * np.array([100, -1])
        comparisons[name] = dict(accuracy_gain_pp=float(delta[:, 0].mean() * 100),
            token_saving=float(1 - measured["selected"][:, 1].mean() / measured[name][:, 1].mean()),
            full_tokens_saved=float(-delta[:, 1].mean()), ci95=np.quantile(samples, [.025, .975], axis=0).T.tolist())
    gate = all(c["accuracy_gain_pp"] >= p["required_accuracy_gain_pp"] and
               c["token_saving"] >= p["required_token_saving"] for c in comparisons.values())
    final = select(x, features, y, correct, tokens, terminal, p, p["seed"], p["outer_folds"])
    _, head = deploy(final["selected"], x, features, y, x, features, terminal, p)
    report = dict(means={k: dict(accuracy=float(a[:, 0].mean()), full_tokens=float(a[:, 1].mean())) for k, a in measured.items()},
                  comparisons=comparisons, training_gate_passed=gate,
                  outer_folds_feasible=sum(f["feasible"] for f in folds), folds=folds, final=final,
                  choices={k: a.tolist() for k, a in choices.items()},
                  per_question={k: a.tolist() for k, a in measured.items()})
    return report, dict(head=head, recipe=final["selected"], protocol=p)


def run(protocol_path, source, audit_dir, output):
    require(not output.exists(), "Preserve previous runs")
    start = time.perf_counter()
    p, rows, x, features, correct, tokens, audit = load_inputs(protocol_path, source, audit_dir)
    report, model = nested_fit(p, rows, x, features, correct, tokens)
    output.mkdir(parents=True)
    joblib.dump(model, output / "model.joblib", compress=3)
    report.update(status="training_only_development", validation_used=False, fresh_validation_required=True,
                  training_ids=[r["id"] for r in rows], protocol_sha256=digest(protocol_path),
                  training_audit_sha256=digest(audit_dir / "AUDIT.json"),
                  training_arrays_sha256=audit["training_arrays_sha256"],
                  model_sha256=digest(output / "model.joblib"), total_s=time.perf_counter() - start,
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  versions={k: version(k) for k in ("numpy", "scipy", "scikit-learn", "joblib")},
                  interpretation=p["interpretation"])
    write_json(output / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("protocol", "source", "audit-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.protocol, args.source, args.audit_dir, args.output)
    print(json.dumps({k: result[k] for k in ("means", "comparisons", "training_gate_passed", "total_s")}, indent=2))
