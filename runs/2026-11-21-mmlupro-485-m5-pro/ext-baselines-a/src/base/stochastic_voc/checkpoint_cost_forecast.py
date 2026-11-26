"""Freeze a trace-informed cost forecast before unlocking the deployment outcomes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from stochastic_voc import evidence_restart_confirm as experiment
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.short_path import feature_vector
from voc_controller.pipeline import read_jsonl


LOCK = experiment.REG.with_name("CHECKPOINT_COST_FORECAST.json")
NUMERIC = re.compile(r"\d+(?:\.\d+)?")
MATH = re.compile(r"[=+*/×÷]|\\(?:times|div|frac)\b|\b(?:minus|plus|divided|subtract|multiply)\b", re.I)


def trace_features(question, state):
    text = state["text"]
    stated = set(NUMERIC.findall(question))
    found = NUMERIC.findall(text)
    return np.r_[feature_vector(question), np.log1p(len(MATH.findall(text))),
                 np.log1p(len(set(found) & stated)), np.log1p(len(set(found) - stated)),
                 np.log1p(text.count("\n")), len(state["reasoning"]) / 64]


def fit(features, values, strength):
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    standard = np.c_[np.ones(len(features)), (features - center) / scale]
    penalty = np.r_[0, np.full(features.shape[1], strength)]
    beta = np.linalg.solve(standard.T @ standard + np.diag(penalty), standard.T @ values)
    return {"center": center.tolist(), "scale": scale.tolist(), "beta": beta.tolist(), "penalty": strength}


def predict(model, matrix):
    standard = np.c_[np.ones(len(matrix)), (matrix - model["center"]) / model["scale"]]
    return np.maximum(1, standard @ model["beta"])


def measures(predicted, actual):
    return {"wape": float(np.abs(predicted - actual).sum() / actual.sum()),
            "relative_bias": float((predicted - actual).sum() / actual.sum()),
            "mean_forecast": float(predicted.mean()), "mean_actual": float(actual.mean())}


def samples(registration, evidence, arm):
    questions = {row["id"]: row["question"] for row in read_jsonl(registration.with_name("cohort.jsonl"))}
    rows = [row for block in read_jsonl(evidence) for row in block["arms"][arm]["rows"]]
    ids = [row["problem_id"] for row in rows]
    assert len({(row["problem_id"], row["seed"]) for row in rows}) == 2 * len(questions) == len(rows)
    assert all(len(row["state"]["reasoning"]) <= 64 for row in rows)
    matrix = np.asarray([trace_features(questions[r["problem_id"]], r["state"]) for r in rows])
    return questions, ids, rows, matrix, np.asarray([r["output_tokens"] for r in rows])


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    held = json.loads((experiment.TEST_OUT / "manifest.json").read_text())
    assert held["status"] == "running" and not (experiment.TEST_OUT / "AUDIT.json").exists()
    original = json.loads(experiment.FORECAST.read_text())
    selected = json.loads(experiment.run.FROZEN.read_text())["arm"]
    src = experiment.DEV_OUT / "batches.jsonl"
    questions, ids, _, data, values = samples(experiment.DEV_REG, src, selected)
    groups = sorted(questions, key=lambda q: sha256(("restart-cost|" + q).encode()).digest())
    folds = {q: i % 5 for i, q in enumerate(groups)}
    fold_id = np.asarray([folds[q] for q in ids])
    choices = []
    for strength in (12., 48., 192., 768.):
        estimate = np.empty(len(values))
        for fold in range(5):
            training = fold_id != fold
            model = fit(data[training], values[training], strength)
            estimate[~training] = predict(model, data[~training])
        choices.append({"penalty": strength, **measures(estimate, values)})
    best = min(choices, key=lambda choice: choice["wape"])
    result = {"frozen_utc": utc(), "held_completed_before_freeze": held["states"],
              "held_outcomes_loaded_at_freeze": False, "selected_arm": selected,
              "target": "Complete generated tokens, including the observed native prefix and every retry.",
              "comparison": "Secondary paired forecast comparison on the locked deployment traces. "
                            "The 64-token forecast sees only the native checkpoint and never changes execution.",
              "inputs": {str(p): digest(p) for p in (experiment.REG, experiment.FORECAST,
                         experiment.DEV_REG, src, Path(__file__))},
              "development_only": {"questions": len(questions), "folds": 5,
                                   "query_only_wape": original["oof_wape"], "checkpoint_options": choices},
              "model": fit(data, values, best["penalty"])}
    write(LOCK, result)
    print(json.dumps({"query_only": original["oof_wape"], "checkpoint": best, "frozen": result["frozen_utc"]}))


def audit():
    frozen = json.loads(LOCK.read_text())
    assert all(digest(p) == value for p, value in frozen["inputs"].items())
    held = json.loads((experiment.TEST_OUT / "manifest.json").read_text())
    assert held["status"] == "complete" and held["states"] == 448
    src = experiment.TEST_OUT / "batches.jsonl"
    questions, ids, rows, data, values = samples(experiment.REG, src, "candidate")
    baseline = json.loads(experiment.FORECAST.read_text())
    lexical = np.asarray([experiment.prediction(baseline, questions[q]) for q in ids])
    checkpoint = predict(frozen["model"], data)
    metrics = {}
    for name, domain in (("combined", ""), ("ASDiv", "asdiv:"), ("AllArith", "cogcomp:")):
        mask = np.asarray([q.startswith(domain) for q in ids])
        assert len(set(q for q, active in zip(ids, mask, strict=True) if active)) * 2 == mask.sum()
        actual = values[mask]
        size = len(actual) // 16
        # The ledger order is seed 1 followed by seed 2 within each eight-question hardware batch.
        errors = np.abs(checkpoint[mask] - actual) - np.abs(lexical[mask] - actual)
        block = np.c_[errors.reshape(size, 16).sum(axis=1), actual.reshape(size, 16).sum(axis=1)]
        rng = np.random.default_rng(100343)
        if name == "combined":
            index = np.c_[rng.integers(12, size=(20000, 12)), 12 + rng.integers(16, size=(20000, 16))]
        else:
            index = rng.integers(size, size=(20000, size))
        draws = block[index].sum(axis=1)
        metrics[name] = {"questions": len(actual) // 2, "query_only": measures(lexical[mask], actual),
                         "checkpoint": measures(checkpoint[mask], actual),
                         "checkpoint_minus_query_wape_ci95": np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]).tolist()}
    assert all(r["route"] for r in rows)
    output = experiment.TEST_OUT / "CHECKPOINT_COST_AUDIT.json"
    write(output, {"metrics": metrics, "lock_sha256": digest(LOCK), "trace_sha256": digest(src)})
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("freeze", "audit"))
    {"freeze": freeze, "audit": audit}[parser.parse_args().mode]()
