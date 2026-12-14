"""Nested training-only test of full frozen states versus constant predictions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import BANK
from scripts.repeated_pilot_model import arrays, numeric, targets
from voc_controller.pipeline import read_jsonl, write_json


def project(train_x, test_x):
    mean, scale = train_x.mean(0), np.maximum(train_x.std(0), .05)
    return ((np.clip((part-mean)/scale, -6, 6) / np.sqrt(train_x.shape[1]))
            for part in (train_x, test_x))


def forecast(train, hold, x, hidden, y, mode, alpha):
    if mode == "constant":
        raw = np.tile(y[train].mean(0), (len(hold), 1))
    else:
        a, b = project(hidden[train], hidden[hold])
        if mode == "full_hidden_numeric":
            c, d = project(x[train], x[hold])
            a, b = np.column_stack((a, c))/np.sqrt(2), np.column_stack((b, d))/np.sqrt(2)
        center, target = a.mean(0), y[train].mean(0)
        a, b = a-center, b-center
        dual = np.linalg.solve(a @ a.T + alpha*np.eye(len(train)), y[train]-target)
        raw = b @ a.T @ dual + target
    joint = np.maximum(raw[:,1:9].reshape(-1,2,4), 0)
    sums = joint.sum(2, keepdims=True)
    joint = np.divide(joint, sums, out=np.full_like(joint, .25), where=sums>1e-12)
    return (joint[:,:,1]-joint[:,:,2], np.maximum(raw[:,9:12]*1024, 1))


def run(source, destination):
    source, destination = Path(source), Path(destination)
    require(not (destination / "DIAGNOSTIC.json").exists(), "Preserve prior diagnostic")
    config_path = destination / "DESIGN.json"
    config = json.loads(config_path.read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    registration = json.loads((BANK / "manifest.json").read_text())
    inputs = [source / "train.jsonl", source / "train-hidden.npy", BANK / "train.jsonl"]
    expected = [manifest["train_sha256"], manifest["train_hidden_sha256"], registration["cohort_sha256"]["train"]]
    for path, value in zip(inputs, expected, strict=True):
        require(digest(path) == value, "Changed training input")
    rows, bank = read_jsonl(inputs[0]), read_jsonl(inputs[2])
    require([r["id"] for r in rows] == [r["id"] for r in bank], "Changed roster")
    hidden = np.load(inputs[1], allow_pickle=False)
    require(np.isfinite(hidden).all() and len(hidden)==len(rows), "Invalid features")
    correct, tokens = arrays(rows, {r["id"]:r["answer"] for r in bank})
    x, y = numeric(rows), targets(correct, tokens)
    truth = correct.mean(1)[:,1:] - correct.mean(1)[:,:1]
    candidates = [(mode, alpha) for mode in config["feature_modes"] for alpha in config["alphas"]]
    candidates.append(("constant", 0.0))
    oof, costs = np.zeros_like(truth), np.zeros((len(rows),3))
    mean_oof, mean_cost = np.zeros_like(truth), np.zeros_like(costs)
    folds = []
    for fold, (train, hold) in enumerate(KFold(6, shuffle=True, random_state=20261114).split(rows)):
        score = []
        splits = list(KFold(4, shuffle=True, random_state=314159+fold).split(train))
        for mode, alpha in candidates:
            inner = np.zeros_like(truth[train])
            for fit, validation in splits:
                inner[validation] = forecast(train[fit], train[validation], x, hidden, y, mode, alpha)[0]
            score.append(dict(mode=mode, alpha=alpha, inner_mse=float(np.mean((inner-truth[train])**2))))
        chosen = min(score, key=lambda r:(r["inner_mse"], r["mode"]!="constant", r["alpha"]))
        oof[hold], costs[hold] = forecast(train, hold, x, hidden, y, chosen["mode"], chosen["alpha"])
        mean_oof[hold], mean_cost[hold] = forecast(train, hold, x, hidden, y, "constant", 0.0)
        folds.append(dict(fold=fold, chosen=chosen, candidates=score, heldout_ids=[rows[i]["id"] for i in hold],
                          outer_mse=float(np.mean((oof[hold]-truth[hold])**2)),
                          constant_outer_mse=float(np.mean((mean_oof[hold]-truth[hold])**2))))
    metrics = {}
    for name, gains, prediction_cost in (("nested_full_state", oof, costs), ("constant", mean_oof, mean_cost)):
        action = np.argmax(np.column_stack((np.zeros(len(rows)), gains)) -
                           config["fixed_price"]*(prediction_cost-prediction_cost[:,:1])/1024, axis=1)
        action[np.array([r["prefix_finish"]!="length" for r in rows])] = 0
        quality = correct[np.arange(len(rows)), :, action].mean(1)
        token_cost = tokens[np.arange(len(rows)), :, action].mean(1)
        metrics[name] = dict(gain_mse=float(np.mean((gains-truth)**2)),
                            cost_mae=float(np.mean(np.abs(prediction_cost-tokens.mean(1)))),
                            accuracy=float(quality.mean()), full_tokens=float(token_cost.mean()),
                            utility=float((quality-config["fixed_price"]*token_cost/1024).mean()),
                            selected_actions=action.tolist())
    improvement=1-metrics["nested_full_state"]["gain_mse"]/metrics["constant"]["gain_mse"]
    utility_delta=metrics["nested_full_state"]["utility"]-metrics["constant"]["utility"]
    report=dict(training_only=True, evaluation_answers_read=False, evaluation_outcomes_read=False,
                validation_outcomes_read=False, captured_utc=datetime.now(timezone.utc).isoformat(),
                questions=len(rows), hidden_width=hidden.shape[1], outer_folds=6, inner_folds=4,
                metrics=metrics, folds=folds, relative_mse_improvement=improvement, utility_delta=utility_delta,
                development_gate_passed=bool(improvement>=config["minimum_relative_gain_mse_improvement"] and utility_delta>0),
                interpretation="Exploratory training-only nested feature study. The development gate does not establish population improvement; do not substitute for the frozen pilot or reuse its evaluation as independent confirmation.",
                source_sha256={str(p):digest(p) for p in inputs}, design_sha256=digest(config_path), script_sha256=digest(__file__))
    write_json(destination / "DIAGNOSTIC.json",report)
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--destination",required=True)
    a=p.parse_args();r=run(a.source,a.destination)
    print(json.dumps({k:r[k] for k in ("metrics","relative_mse_improvement","utility_delta","development_gate_passed")},indent=2))
