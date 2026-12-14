"""Train a cost-sensitive plan classifier on audited repeated training actions.

The question, observed prefix and frozen hidden state are the only predictors.
All model/price selection is nested by question. This is reused development
data and cannot establish independent confirmation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_model import arrays, numeric
from scripts.signal_scale_design import BANK
from scripts.text_signal_model import documents
from voc_controller.pipeline import read_jsonl, write_json


def make_features(rows, hidden, mode):
    transform = dict(mode=mode, numeric=StandardScaler().fit(numeric(rows)))
    if mode in ("hidden", "rbf"):
        transform["pca"] = PCA(n_components=16, svd_solver="randomized", random_state=20261121).fit(hidden)
        h = transform["pca"].transform(hidden)
        transform["hidden_scale"] = StandardScaler().fit(h)
    if mode == "text":
        transform["text"] = TfidfVectorizer(max_features=2000, min_df=3, ngram_range=(1, 2),
                                          sublinear_tf=True).fit(documents(rows))
    z = encode(transform, rows, hidden)
    if mode == "rbf":
        transform["rbf"] = Nystroem(kernel="rbf", gamma=1 / z.shape[1], n_components=64,
                                    random_state=20261121).fit(z)
        z = transform["rbf"].transform(z)
    return transform, z


def encode(transform, rows, hidden):
    z = np.clip(transform["numeric"].transform(numeric(rows)), -6, 6)
    if "pca" in transform:
        h = transform["hidden_scale"].transform(transform["pca"].transform(hidden))
        z = np.column_stack((z, np.clip(h, -6, 6)))
    if "text" in transform:
        z = sparse.hstack((sparse.csr_matrix(z / np.sqrt(z.shape[1])),
                           transform["text"].transform(documents(rows))), format="csr")
    if "rbf" in transform:
        z = transform["rbf"].transform(z)
    return z


def fit_policy(z, correct, tokens, candidate, price, weight_floor):
    accuracy, cost = correct.mean(1), tokens.mean(1)
    utility = accuracy - price * cost / 1024
    # A true utility tie chooses the cheaper action, then the smaller index.
    labels = np.array([min(range(3), key=lambda a: (-u[a], t[a], a)) for u, t in zip(utility, cost)])
    sorted_u = np.sort(utility, axis=1)
    weights = np.maximum(sorted_u[:, -1] - sorted_u[:, -2], weight_floor)
    weights /= weights.mean()
    if len(np.unique(labels)) == 1:
        return dict(action=int(labels[0]))
    classifier = LogisticRegression(C=candidate["C"], solver="lbfgs", max_iter=800, tol=1e-6,
                                    random_state=20261121)
    classifier.fit(z, labels, sample_weight=weights)
    require(int(classifier.n_iter_.max()) < 800, "Classifier did not converge")
    return dict(classifier=classifier)


def infer(head, z, terminal):
    a = np.full(z.shape[0], head["action"], dtype=int) if "action" in head else head["classifier"].predict(z)
    a[terminal] = 0
    return a


def measured(correct, tokens, a):
    i = np.arange(len(a))
    return np.column_stack((correct[i, :, a].mean(1), tokens[i, :, a].mean(1)))


def choose(rows, hidden, correct, tokens, protocol, seed, folds):
    terminal = np.array([r["prefix_finish"] != "length" for r in rows])
    split = list(KFold(folds, shuffle=True, random_state=seed).split(rows))
    actions, records = {}, []
    for c, candidate in enumerate(protocol["candidates"]):
        by_price = {price: np.full(len(rows), -1, dtype=int) for price in protocol["prices"]}
        for train, hold in split:
            require(not set(train) & set(hold), "Question leakage")
            tr, ho = [rows[i] for i in train], [rows[i] for i in hold]
            transform, z = make_features(tr, hidden[train], candidate["mode"])
            zh = encode(transform, ho, hidden[hold])
            for price in by_price:
                head = fit_policy(z, correct[train], tokens[train], candidate, price, protocol["weight_floor"])
                by_price[price][hold] = infer(head, zh, terminal[hold])
        for price, a in by_price.items():
            require((a >= 0).all(), "Missing inner choices")
            v = measured(correct, tokens, a)
            key = f"plan/{c}/price/{price:g}"
            actions[key] = a
            records.append(dict(key=key, kind="learned", candidate=c, price=price,
                                accuracy=float(v[:, 0].mean()), full_tokens=float(v[:, 1].mean())))
    for action in range(3):
        a = np.full(len(rows), action); a[terminal] = 0
        v = measured(correct, tokens, a); key = f"fixed/{action}"
        actions[key] = a
        records.append(dict(key=key, kind="fixed", action=action,
                            accuracy=float(v[:, 0].mean()), full_tokens=float(v[:, 1].mean())))
    order = lambda r: (-r["accuracy"], r["full_tokens"], r["key"])
    fixed = min([r for r in records if r["kind"] == "fixed"], key=order)
    quality = min([r for r in records if r["kind"] == "fixed" or r["price"] == 0], key=order)
    floor = max(fixed["accuracy"], quality["accuracy"])
    ceiling = (1 - protocol["required_token_saving"]) * min(fixed["full_tokens"], quality["full_tokens"])
    eligible = [r for r in records if r["accuracy"] >= floor and r["full_tokens"] <= ceiling]
    selected = min(eligible, key=order) if eligible else quality
    return dict(selected=selected, quality=quality, fixed=fixed, feasible=bool(eligible),
                quality_floor=floor, token_ceiling=ceiling, candidates=records)


def deploy(recipe, tr, ht, correct, tokens, ho, hh, protocol):
    terminal = np.array([r["prefix_finish"] != "length" for r in ho])
    if recipe["kind"] == "fixed":
        a = np.full(len(ho), recipe["action"]); a[terminal] = 0
        return a, dict(action=recipe["action"])
    candidate = protocol["candidates"][recipe["candidate"]]
    transform, z = make_features(tr, ht, candidate["mode"])
    head = fit_policy(z, correct, tokens, candidate, recipe["price"], protocol["weight_floor"])
    return infer(head, encode(transform, ho, hh), terminal), dict(transform=transform, head=head)


def run(source, audit_path, protocol_path, output):
    require(not output.exists(), "Preserve earlier runs")
    start = time.perf_counter(); p = json.loads(protocol_path.read_text()); audit = json.loads(audit_path.read_text())
    require(p["training_only"] is True and p["validation_used"] is False, "Training only")
    for name, sha in p["source_sha256"].items(): require(digest(name) == sha, "Changed source: " + name)
    require(audit["validation_used"] is False and audit["audit_passed_utc"], "Training audit required")
    for name, sha in audit["training_source_sha256"].items(): require(digest(source / name) == sha, "Changed training file")
    require(digest(BANK / "train.jsonl") == p["training_bank_sha256"], "Changed bank")
    rows, bank = read_jsonl(source / "train.jsonl"), read_jsonl(BANK / "train.jsonl")
    require([r["id"] for r in rows] == [r["id"] for r in bank] and len(rows) == 512, "Wrong training roster")
    hidden = np.load(source / "train-hidden.npy", allow_pickle=False)
    require(hidden.shape == (512, 1024) and np.isfinite(hidden).all(), "Invalid features")
    correct, tokens = arrays(rows, {r["id"]: r["answer"] for r in bank})
    choices = {k: np.full(len(rows), -1, dtype=int) for k in ("selected", "quality", "fixed")}; folds = []
    with threadpool_limits(limits=1):
        for f, (train, hold) in enumerate(KFold(p["outer_folds"], shuffle=True, random_state=p["seed"]).split(rows)):
            tr, ho = [rows[i] for i in train], [rows[i] for i in hold]
            decision = choose(tr, hidden[train], correct[train], tokens[train], p, p["seed"] + f + 1, p["inner_folds"])
            for name in choices:
                choices[name][hold], _ = deploy(decision[name], tr, hidden[train], correct[train], tokens[train], ho, hidden[hold], p)
            folds.append(dict(fold=f, train_ids=[r["id"] for r in tr], hold_ids=[r["id"] for r in ho], **decision))
            print(json.dumps(dict(fold=f, feasible=decision["feasible"], selected=decision["selected"]["key"], elapsed_s=time.perf_counter()-start)), flush=True)
        final = choose(rows, hidden, correct, tokens, p, p["seed"], p["outer_folds"])
        _, model = deploy(final["selected"], rows, hidden, correct, tokens, rows, hidden, p)
    require(all((a >= 0).all() for a in choices.values()), "Missing outer choices")
    v = {k: measured(correct, tokens, a) for k, a in choices.items()}; comparisons = {}
    boot = np.random.default_rng(p["seed"]).integers(0, len(rows), (2000, len(rows)))
    for name in ("quality", "fixed"):
        delta = v["selected"] - v[name]; samples = delta[boot].mean(1) * np.array([100, -1])
        comparisons[name] = dict(accuracy_gain_pp=float(delta[:, 0].mean()*100),
            token_saving=float(1-v["selected"][:, 1].mean()/v[name][:, 1].mean()),
            full_tokens_saved=float(-delta[:, 1].mean()), ci95=np.quantile(samples, [.025, .975], axis=0).T.tolist())
    gate = all(c["accuracy_gain_pp"] >= p["required_accuracy_gain_pp"] and c["token_saving"] >= p["required_token_saving"] for c in comparisons.values())
    output.mkdir(parents=True); joblib.dump(dict(model=model, recipe=final["selected"], protocol=p), output/"model.joblib", compress=3)
    report = dict(status="training_only_development", validation_used=False, new_gpu_used=False,
        protocol_sha256=digest(protocol_path), training_source_sha256=audit["training_source_sha256"],
        training_ids=[r["id"] for r in rows], means={k:dict(accuracy=float(a[:, 0].mean()), full_tokens=float(a[:, 1].mean())) for k, a in v.items()},
        comparisons=comparisons, training_gate_passed=gate, outer_folds_feasible=sum(f["feasible"] for f in folds),
        folds=folds, final=final, choices={k:a.tolist() for k,a in choices.items()}, per_question={k:a.tolist() for k,a in v.items()},
        total_s=time.perf_counter()-start, finished_utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=digest(output/"model.joblib"), interpretation=p["interpretation"])
    write_json(output/"DIAGNOSTIC.json", report);return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("source", "audit-path", "protocol-path", "output"): parser.add_argument("--"+name, type=Path, required=True)
    a=parser.parse_args(); r=run(a.source, a.audit_path, a.protocol_path, a.output)
    print(json.dumps({k:r[k] for k in ("means", "comparisons", "training_gate_passed", "total_s")}, indent=2))
