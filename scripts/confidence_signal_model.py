"""Training-only next-token confidence features for the repeated signal bank."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import digest, require
from scripts.frozen_head_confidence import FIELDS, REVISION, project
from scripts.nonlinear_signal_model import fit_candidate, predict_candidate, select
from scripts.repeated_pilot_model import arrays, numeric, targets
from scripts.signal_scale_model import choices, metrics

HEAD_SHA256 = "8f29acf519434862d95613b2b4f6b9d14933a5e4d16baebf8ac0b33b410acfb6"


def confidence_features(rows, hidden, directory):
    directory = Path(directory)
    metadata = json.loads((directory / "HEAD_METADATA.json").read_text())
    weights = directory / "tied_embedding.bf16.bin"
    require(metadata["revision"] == REVISION and metadata["tensor_sha256"] == HEAD_SHA256 and
            digest(weights) == HEAD_SHA256, "Changed pinned output head")
    require(metadata["shape"] == [151936, 1024] and metadata["features"] == list(FIELDS), "Changed feature contract")
    require(metadata["think_end_id"] == 151668 and metadata["eos_id"] == 151645, "Changed registered token identities")
    require(hidden.shape == (len(rows), 1024), "Mismatched causal state features")
    start = time.perf_counter()
    matrix = np.memmap(weights, dtype="<u2", mode="r", shape=(151936, 1024))
    values = project(hidden, matrix, metadata["think_end_id"], metadata["eos_id"], [r["prefix_ids"][-1] for r in rows])
    return values, dict(wall_s=time.perf_counter()-start, head_tensor_sha256=HEAD_SHA256,
        new_gpu_forwards=0, generated_tokens=0, gold_used=False,
        interpretation="Untempered next-token statistics of the pinned feature model; not calibrated answer correctness or measured online latency")


def design(rows, extra):
    require(extra.shape == (len(rows), len(FIELDS)) and np.isfinite(extra).all(), "Invalid aligned confidence features")
    return np.column_stack((numeric(rows), extra))


def train(rows, hidden, gold, config, extra):
    require(len({r["id"] for r in rows}) == len(rows), "Question rows must be unique")
    require(set(gold) == {r["id"] for r in rows}, "Gold must contain only this training roster")
    require(len(hidden) == len(rows) and np.isfinite(hidden).all(), "Invalid training states")
    x = design(rows, extra)
    correct, tokens = arrays(rows, gold)
    y = targets(correct, tokens)
    truth = correct.mean(1)-correct.mean(1)[:, :1]
    predictions = {name:(np.zeros_like(truth), np.zeros_like(tokens.mean(1))) for name in ("selected", "constant")}
    constant = dict(mode="constant", alpha=0.0)
    folds = []
    for fold, (fit, hold) in enumerate(KFold(config["outer_folds"], shuffle=True, random_state=config["cv_seed"]).split(rows)):
        seed = config["cv_seed"]+fold+1
        chosen, scores = select(x[fit], hidden[fit], y[fit], truth[fit], config, seed, config["inner_folds"])
        for name, candidate in (("selected", chosen), ("constant", constant)):
            head = fit_candidate(x[fit], hidden[fit], y[fit], candidate, seed)
            gain, cost = predict_candidate(head, x[hold], hidden[hold])
            predictions[name][0][hold] = gain; predictions[name][1][hold] = cost
        folds.append(dict(fold=fold, chosen=chosen, scores=scores,
            fit_ids=[rows[i]["id"] for i in fit], hold_ids=[rows[i]["id"] for i in hold]))
    cv = {name:metrics(correct, tokens, g, c, choices(g, c, rows, config["fixed_price"]), config["fixed_price"])
          for name,(g,c) in predictions.items()}
    chosen, scores = select(x, hidden, y, truth, config, config["cv_seed"], config["outer_folds"])
    heads = {name:fit_candidate(x, hidden, y, candidate, config["cv_seed"])
             for name,candidate in (("selected", chosen), ("constant", constant))}
    improvement = 1-cv["selected"]["gain_mse"]/cv["constant"]["gain_mse"]
    utility = cv["selected"]["utility"]-cv["constant"]["utility"]
    return dict(status="training_only", heads=heads, chosen=chosen, candidates=scores, cv=cv, folds=folds,
        training_ids=[r["id"] for r in rows], fixed_price=config["fixed_price"],
        cv_relative_gain_mse_improvement=improvement, cv_utility_delta=utility,
        training_gate_passed=bool(improvement >= .05 and utility > 0),
        extra_features=list(FIELDS), design_width=x.shape[1], head_tensor_sha256=HEAD_SHA256,
        validation_used=False, fresh_validation_required=True)


def decisions(model, rows, hidden, extra):
    x = design(rows, extra)
    require(model["extra_features"] == list(FIELDS) and x.shape[1] == model["design_width"], "Changed prediction inputs")
    policies = {}
    for name,head in model["heads"].items():
        gain,cost = predict_candidate(head,x,hidden)
        policies[name] = dict(gain=gain.tolist(), tokens=cost.tolist(), choices=choices(gain,cost,rows,model["fixed_price"]).tolist())
    fixed = np.full(len(rows),2,dtype=int)
    fixed[np.asarray([r["prefix_finish"] != "length" for r in rows])] = 0
    policies["fixed384"] = dict(choices=fixed.tolist())
    return dict(ids=[r["id"] for r in rows], policies=policies)
