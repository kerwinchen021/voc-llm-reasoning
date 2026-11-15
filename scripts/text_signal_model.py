"""Causal prefix text and direct contrasts for training-only development."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from scripts.repeated_pilot_model import numeric
from scripts.signal_scale_model import choices, metrics


def documents(rows):
    # Explicit allowlist: sampled final answers and gold never enter the text.
    return [r["question"] + "\nPREFIX\n" + r["prefix_text"] for r in rows]


def direct_targets(correct, tokens):
    means = correct.mean(1)
    return np.column_stack((means[:, 1:] - means[:, :1], tokens.mean(1) / 1024))


def features(head, rows, hidden):
    x = numeric(rows)
    num = np.clip((x - head["center"]) / head["scale"], -6, 6) / np.sqrt(x.shape[1])
    blocks = [sparse.csr_matrix(num)]
    if head["mode"] == "hidden":
        h = np.clip((hidden - head["hidden_center"]) / head["hidden_scale"], -6, 6)
        blocks.append(sparse.csr_matrix(h / np.sqrt(hidden.shape[1])))
    else:
        blocks.append(head["vectorizer"].transform(documents(rows)))
    return sparse.hstack(blocks, format="csr") / np.sqrt(len(blocks))


def fit(rows, hidden, targets, candidate):
    head = dict(candidate)
    if candidate["mode"] == "constant":
        head["mean"] = targets.mean(0)
        return head
    x = numeric(rows)
    head.update(center=x.mean(0), scale=np.maximum(x.std(0), .05))
    if head["mode"] == "hidden":
        head.update(hidden_center=hidden.mean(0), hidden_scale=np.maximum(hidden.std(0), .05))
    else:
        word = head["mode"] == "word"
        head["vectorizer"] = TfidfVectorizer(
            analyzer="word" if word else "char_wb",
            ngram_range=(1, 2) if word else (3, 5),
            max_features=2000 if word else 4000, min_df=3,
            sublinear_tf=True, dtype=np.float64,
        ).fit(documents(rows))
    head["ridge"] = Ridge(alpha=candidate["alpha"], solver="lsqr", tol=1e-6, max_iter=2000)
    head["ridge"].fit(features(head, rows, hidden), targets)
    return head


def predict(head, rows, hidden):
    raw = (np.tile(head["mean"], (len(rows), 1)) if head["mode"] == "constant"
           else head["ridge"].predict(features(head, rows, hidden)))
    gain = np.column_stack((np.zeros(len(rows)), np.clip(raw[:, :2], -1, 1)))
    return gain, np.maximum(raw[:, 2:] * 1024, 1)


def evaluate(head, rows, hidden, correct, tokens, price):
    gain, cost = predict(head, rows, hidden)
    return metrics(correct, tokens, gain, cost, choices(gain, cost, rows, price), price)


def select(rows, hidden, correct, tokens, candidates, seed, folds, price):
    from sklearn.model_selection import KFold
    targets = direct_targets(correct, tokens)
    scores = []
    for candidate in candidates:
        gain = np.zeros((len(rows), 3)); cost = np.zeros_like(gain)
        for train, hold in KFold(folds, shuffle=True, random_state=seed).split(rows):
            head = fit([rows[i] for i in train], hidden[train], targets[train], candidate)
            gain[hold], cost[hold] = predict(head, [rows[i] for i in hold], hidden[hold])
        score = metrics(correct, tokens, gain, cost, choices(gain, cost, rows, price), price)
        scores.append(dict(**candidate, **{k:score[k] for k in ("gain_mse", "utility", "accuracy", "full_tokens")}))
    # Selection matches the action utility; full nested CV measures overfitting.
    chosen = min(scores, key=lambda s: (-s["utility"], s["mode"] != "constant", s["gain_mse"], s["mode"], s["alpha"]))
    return {k: chosen[k] for k in ("mode", "alpha")}, scores
