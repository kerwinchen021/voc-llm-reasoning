"""Training-only cross-fitted 2x2 decomposition of gain and cost predictions.

This exploratory diagnostic follows the original freeze. It does not replace the
controller or open validation/evaluation outcomes. It reports no confirmation CI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import BANK, CAPS
from scripts.repeated_pilot_model import arrays, fit_head, numeric, predict, targets
from voc_controller.pipeline import read_jsonl, write_json


def diagnose(source, destination, price):
    source, destination = Path(source), Path(destination)
    require(not destination.exists(), "Preserve prior diagnostics")
    require(price >= 0, "Token price must be nonnegative")
    manifest = json.loads((source / "manifest.json").read_text())
    registration = json.loads((BANK / "manifest.json").read_text())
    paths = [source / "train.jsonl", source / "train-hidden.npy", source / "model.json", BANK / "train.jsonl"]
    expected = [manifest["train_sha256"], manifest["train_hidden_sha256"], manifest["model_sha256"],
                registration["cohort_sha256"]["train"]]
    require(not manifest["fixture_only"], "Require real training data")
    for path, value in zip(paths, expected, strict=True):
        require(digest(path) == value, "Changed training input")
    rows, bank = read_jsonl(paths[0]), read_jsonl(paths[3])
    require([r["id"] for r in rows] == [r["id"] for r in bank], "Changed training roster")
    hidden = np.load(paths[1], allow_pickle=False)
    require(len(hidden) == len(rows) and np.isfinite(hidden).all(), "Invalid hidden features")
    original = json.loads(paths[2].read_text())["models"]["numeric"]
    correct, tokens = arrays(rows, {r["id"]:r["answer"] for r in bank})
    x, y = numeric(rows), targets(correct, tokens)
    truth = correct.mean(1) - correct.mean(1)[:, :1]
    mean_cost = tokens.mean(1)
    names = ("learned_gain_learned_cost", "constant_gain_learned_cost",
             "learned_gain_constant_cost", "constant_gain_constant_cost", "fixed384")
    choices = {name:np.zeros(len(rows), dtype=int) for name in names}
    gain_pred, cost_pred = np.zeros_like(truth), np.zeros_like(mean_cost)
    constant_gain, constant_cost = np.zeros_like(truth), np.zeros_like(mean_cost)
    fold_reports = []
    for fold, (train, hold) in enumerate(KFold(6, shuffle=True, random_state=20261114).split(rows)):
        head = fit_head(x[train], hidden[train], y[train], "numeric", original["alpha"])
        pred = predict(head, x[hold], hidden[hold])
        gain_pred[hold], cost_pred[hold] = pred["gain"], pred["tokens"]
        constant_gain[hold], constant_cost[hold] = truth[train].mean(0), mean_cost[train].mean(0)
        for name, gain, cost in (
                (names[0], pred["gain"], pred["tokens"]),
                (names[1], constant_gain[hold], pred["tokens"]),
                (names[2], pred["gain"], constant_cost[hold]),
                (names[3], constant_gain[hold], constant_cost[hold])):
            choices[name][hold] = np.argmax(gain - price * (cost - cost[:, :1]) / 1024, axis=1)
        choices["fixed384"][hold] = CAPS.index(384)
        for name in names:
            for index in hold:
                if rows[index]["prefix_finish"] != "length":
                    choices[name][index] = 0
        fold_reports.append(dict(fold=fold, training_ids=[rows[i]["id"] for i in train],
                                 heldout_ids=[rows[i]["id"] for i in hold]))
    metrics, decision_rows = {}, []
    for name, selected in choices.items():
        accuracy = correct[np.arange(len(rows)), :, selected].mean(1)
        cost = tokens[np.arange(len(rows)), :, selected].mean(1)
        metrics[name] = dict(accuracy=float(accuracy.mean()), full_tokens=float(cost.mean()),
                             utility=float((accuracy-price*cost/1024).mean()),
                             action_counts={str(cap):int((selected==k).sum()) for k,cap in enumerate(CAPS)},
                             choices_differ_from_learned_both=int((selected != choices[names[0]]).sum()))
        for record in fold_reports:
            hold = [i for i,r in enumerate(rows) if r["id"] in record["heldout_ids"]]
            record.setdefault("metrics", {})[name] = dict(accuracy=float(accuracy[hold].mean()),
                                                          full_tokens=float(cost[hold].mean()))
    for i, row in enumerate(rows):
        decision_rows.append(dict(id=row["id"], choices={name:int(v[i]) for name,v in choices.items()}))
    report = dict(training_only=True, evaluation_answers_read=False, evaluation_outcomes_read=False,
                  validation_outcomes_read=False, captured_utc=datetime.now(timezone.utc).isoformat(),
                  questions=len(rows), repeats=correct.shape[1], folds=6, fold_seed=20261114,
                  price=price, price_origin="Fixed at the earlier validation-selected primary value; not selected on these diagnostic outcomes",
                  original_numeric_alpha=original["alpha"], metrics=metrics,
                  prediction_error=dict(learned_gain_mse=float(np.mean((gain_pred[:,1:]-truth[:,1:])**2)),
                    constant_gain_mse=float(np.mean((constant_gain[:,1:]-truth[:,1:])**2)),
                    learned_cost_mae=float(np.mean(np.abs(cost_pred-mean_cost))),
                    constant_cost_mae=float(np.mean(np.abs(constant_cost-mean_cost)))),
                  fold_reports=fold_reports, decisions=decision_rows,
                  interpretation="Exploratory cross-fitted training diagnostic, not independent confirmation or a replacement model. Fold training sets overlap; no nominal iid confidence interval is reported. Include these controls prospectively on new data.",
                  source_sha256={str(p):digest(p) for p in paths}, script_sha256=digest(__file__))
    destination.mkdir(parents=True)
    write_json(destination / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--price", type=float, default=.15)
    args = parser.parse_args()
    result = diagnose(args.source, args.destination, args.price)
    print(json.dumps({k:result[k] for k in ("training_only", "metrics", "prediction_error")}, indent=2))
