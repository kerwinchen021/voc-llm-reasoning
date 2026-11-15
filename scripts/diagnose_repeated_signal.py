"""Training-only gain prediction checks against a constant out-of-fold control.

This diagnostic never opens validation/evaluation rows or the official answer
table. It does not change the already frozen controller or select a new policy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import BANK
from scripts.repeated_pilot_model import arrays, fit_head, numeric, predict, targets
from voc_controller.pipeline import read_jsonl, write_json


def diagnose(source, destination):
    from sklearn.model_selection import KFold

    source, destination = Path(source), Path(destination)
    require(not destination.exists(), "Preserve prior diagnostics")
    manifest = json.loads((source / "manifest.json").read_text())
    registration = json.loads((BANK / "manifest.json").read_text())
    require(manifest["fixture_only"] is False, "Require real training acquisition")
    inputs = [source / "train.jsonl", source / "train-hidden.npy", source / "model.json", BANK / "train.jsonl"]
    for path, expected in zip(inputs, (manifest["train_sha256"], manifest["train_hidden_sha256"],
                  manifest["model_sha256"], registration["cohort_sha256"]["train"]), strict=True):
        require(digest(path) == expected, "Changed training input")
    rows, bank = read_jsonl(inputs[0]), read_jsonl(inputs[3])
    require([r["id"] for r in rows] == [r["id"] for r in bank], "Changed training roster")
    hidden = np.load(inputs[1])
    require(len(hidden) == len(rows) and np.isfinite(hidden).all(), "Invalid training features")
    correct, tokens = arrays(rows, {r["id"]: r["answer"] for r in bank})
    y, x = targets(correct, tokens), numeric(rows)
    contrasts = correct[:, :, 1:] - correct[:, :, 0, None]
    truth = contrasts.mean(1)
    folds = list(KFold(6, shuffle=True, random_state=20261114).split(rows))
    controls = {"zero_gain": np.zeros_like(truth), "fold_mean_gain": np.zeros_like(truth)}
    for train, hold in folds:
        controls["fold_mean_gain"][hold] = truth[train].mean(0)
    candidates = []
    for mode in ("numeric", "semantic"):
        for alpha in (1., 10., 100., 1000., 10000.):
            oof = np.zeros_like(truth)
            for train, hold in folds:
                head = fit_head(x[train], hidden[train], y[train], mode, alpha)
                oof[hold] = predict(head, x[hold], hidden[hold])["gain"][:, 1:]
            candidates.append(dict(mode=mode, alpha=alpha, gain_mse=float(np.mean((oof-truth)**2)),
                                   gain_mse_by_action=np.mean((oof-truth)**2, axis=0).tolist(),
                                   prospective_extra_regularization=alpha > 100))
    noise = np.var(contrasts, axis=1, ddof=1).mean(0) / correct.shape[1]
    observed = np.var(truth, axis=0, ddof=1)
    report = dict(training_only=True, evaluation_answers_read=False, evaluation_outcomes_read=False,
                  captured_utc=datetime.now(timezone.utc).isoformat(), questions=len(rows), repeats=correct.shape[1],
                  fixed_folds=6, seed=20261114, controls={name:dict(gain_mse=float(np.mean((p-truth)**2)),
                    gain_mse_by_action=np.mean((p-truth)**2, axis=0).tolist()) for name,p in controls.items()},
                  candidates=candidates, train_action_accuracy=correct.mean((0,1)).tolist(),
                  train_mean_tokens=tokens.mean((0,1)).tolist(), mean_gains=truth.mean(0).tolist(),
                  observed_variance_of_question_means=observed.tolist(),
                  estimated_mean_sampling_variance=noise.tolist(),
                  difference_of_variance_estimates=(observed-noise).tolist(),
                  interpretation="Exploratory training-only diagnostic after original model freeze. Additional regularization does not replace that model. Four repeats give noisy variance estimates; difference of variance estimates is not a confidence bound. Constant controls must be included prospectively in any new confirmation protocol.",
                  source_sha256={str(path):digest(path) for path in inputs}, analysis_sha256=digest(__file__))
    destination.mkdir(parents=True)
    write_json(destination / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.source, args.destination), indent=2))
