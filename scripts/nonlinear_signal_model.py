"""Training-only nonlinear development, separate from the frozen first screen.

All estimators serialize to JSON. No validation rows or labels are accepted by
this module. A promising training diagnostic still requires fresh validation.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import require
from scripts.repeated_pilot_model import arrays, numeric, targets
from scripts.signal_scale_model import choices, metrics, full_design
from scripts.signal_scale_model import fit_candidate as linear_fit
from scripts.signal_scale_model import predict_candidate as linear_predict


def candidate_key(candidate):
    import json
    return (candidate["mode"] != "constant", json.dumps(candidate, sort_keys=True))


def fit_candidate(x, hidden, y, candidate, seed=20261115):
    mode = candidate["mode"]
    if mode not in ("numeric_forest", "hidden_numeric_rbf"):
        return linear_fit(x, hidden, y, candidate)
    if mode == "numeric_forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=128, max_depth=candidate["max_depth"],
                    min_samples_leaf=candidate["min_samples_leaf"], max_features=1.0,
                    random_state=seed, n_jobs=1)
        model.fit(x, y)
        trees = []
        for estimator in model.estimators_:
            t = estimator.tree_
            trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                              feature=t.feature.tolist(), threshold=t.threshold.tolist(),
                              value=t.value[:, :, 0].tolist()))
        return dict(**candidate, seed=seed, features=x.shape[1], outputs=y.shape[1], trees=trees)
    head = dict(**candidate, hidden_mean=hidden.mean(0).tolist(),
                hidden_scale=np.maximum(hidden.std(0), .05).tolist(),
                numeric_mean=x.mean(0).tolist(), numeric_scale=np.maximum(x.std(0), .05).tolist())
    z = rbf_design(head, x, hidden)
    mean = y.mean(0)
    kernel = rbf_kernel(z, z, candidate["gamma"])
    dual = np.linalg.solve(kernel + candidate["alpha"] * np.eye(len(x)), y - mean)
    head.update(training_design=z.tolist(), dual=dual.tolist(), mean=mean.tolist())
    return head


def rbf_design(head, x, hidden):
    # Reuse the same training-only standardized/clipped state representation.
    return full_design(dict(head, mode="full_hidden_numeric"), x, hidden)


def rbf_kernel(x, z, gamma):
    distance = np.maximum((x*x).sum(1)[:, None] + (z*z).sum(1)[None, :] - 2*x@z.T, 0)
    return np.exp(-gamma * distance)


def forest_raw(head, x):
    require(x.shape[1] == head["features"], "Changed numeric feature width")
    # sklearn evaluates tree inputs as float32; preserve threshold boundaries.
    x = np.asarray(x, dtype=np.float32)
    raw = np.zeros((len(x), head["outputs"]))
    for tree in head["trees"]:
        leaves = np.zeros(len(x), dtype=int)
        left, right = np.asarray(tree["left"]), np.asarray(tree["right"])
        features, thresholds = np.asarray(tree["feature"]), np.asarray(tree["threshold"])
        for _ in range(len(left)):
            active = np.flatnonzero(left[leaves] != -1)
            if not len(active):
                break
            nodes = leaves[active]
            leaves[active] = np.where(x[active, features[nodes]] <= thresholds[nodes], left[nodes], right[nodes])
        else:
            raise ValueError("Invalid serialized tree cycle")
        raw += np.asarray(tree["value"])[leaves]
    return raw / len(head["trees"])


def predict_candidate(head, x, hidden):
    if head["mode"] == "numeric_forest":
        raw = forest_raw(head, x)
    elif head["mode"] == "hidden_numeric_rbf":
        z = rbf_design(head, x, hidden)
        raw = rbf_kernel(z, np.asarray(head["training_design"]), head["gamma"]) @ np.asarray(head["dual"]) + head["mean"]
    else:
        return linear_predict(head, x, hidden)
    joint = np.maximum(raw[:, 1:9].reshape(-1, 2, 4), 0)
    sums = joint.sum(2, keepdims=True)
    joint = np.divide(joint, sums, out=np.full_like(joint, .25), where=sums > 1e-12)
    gain = np.column_stack((np.zeros(len(raw)), joint[:, :, 1] - joint[:, :, 2]))
    return gain, np.maximum(raw[:, 9:12] * 1024, 1)


def select(x, hidden, y, truth, config, seed, folds):
    split = list(KFold(folds, shuffle=True, random_state=seed).split(x))
    scores = []
    for candidate in config["candidates"]:
        predicted = np.zeros_like(truth)
        for fit, hold in split:
            head = fit_candidate(x[fit], hidden[fit], y[fit], candidate, seed)
            predicted[hold] = predict_candidate(head, x[hold], hidden[hold])[0]
        scores.append(dict(candidate=candidate, gain_mse=float(np.mean((predicted[:, 1:] - truth[:, 1:])**2))))
    best = min(scores, key=lambda s: (s["gain_mse"], candidate_key(s["candidate"])))
    return best["candidate"], scores


def train(rows, hidden, gold, config):
    require(len({r["id"] for r in rows}) == len(rows), "Question rows must be unique")
    require(set(gold) == {r["id"] for r in rows}, "Gold must contain only this training roster")
    require(len(hidden) == len(rows) and np.isfinite(hidden).all(), "Invalid training features")
    x = numeric(rows)
    correct, tokens = arrays(rows, gold)
    y = targets(correct, tokens)
    truth = correct.mean(1) - correct.mean(1)[:, :1]
    predictions = {name: (np.zeros_like(truth), np.zeros_like(tokens.mean(1))) for name in ("selected", "constant")}
    constant = dict(mode="constant", alpha=0.0)
    folds = []
    for fold, (fit, hold) in enumerate(KFold(config["outer_folds"], shuffle=True, random_state=config["cv_seed"]).split(rows)):
        seed = config["cv_seed"] + fold + 1
        chosen, scores = select(x[fit], hidden[fit], y[fit], truth[fit], config, seed, config["inner_folds"])
        for name, candidate in (("selected", chosen), ("constant", constant)):
            head = fit_candidate(x[fit], hidden[fit], y[fit], candidate, seed)
            gain, cost = predict_candidate(head, x[hold], hidden[hold])
            predictions[name][0][hold] = gain
            predictions[name][1][hold] = cost
        folds.append(dict(fold=fold, chosen=chosen, scores=scores,
                          fit_ids=[rows[i]["id"] for i in fit], hold_ids=[rows[i]["id"] for i in hold]))
    cv = {name: metrics(correct, tokens, g, c, choices(g, c, rows, config["fixed_price"]), config["fixed_price"])
          for name, (g, c) in predictions.items()}
    chosen, scores = select(x, hidden, y, truth, config, config["cv_seed"], config["outer_folds"])
    heads = {name: fit_candidate(x, hidden, y, candidate, config["cv_seed"])
             for name, candidate in (("selected", chosen), ("constant", constant))}
    improvement = 1 - cv["selected"]["gain_mse"] / cv["constant"]["gain_mse"]
    utility = cv["selected"]["utility"] - cv["constant"]["utility"]
    return dict(status="training_only", heads=heads, chosen=chosen, candidates=scores,
                training_ids=[r["id"] for r in rows], folds=folds, cv=cv,
                cv_relative_gain_mse_improvement=improvement, cv_utility_delta=utility,
                training_gate_passed=bool(improvement >= .05 and utility > 0),
                validation_used=False, fresh_validation_required=True, fixed_price=config["fixed_price"])


def decisions(model, rows, hidden):
    x = numeric(rows)
    policies = {}
    for name, head in model["heads"].items():
        gain, cost = predict_candidate(head, x, hidden)
        policies[name] = dict(gain=gain.tolist(), tokens=cost.tolist(), choices=choices(gain, cost, rows, model["fixed_price"]).tolist())
    fixed = np.full(len(rows), 2, dtype=int)
    fixed[np.asarray([r["prefix_finish"] != "length" for r in rows])] = 0
    policies["fixed384"] = dict(choices=fixed.tolist())
    return dict(ids=[r["id"] for r in rows], policies=policies)
