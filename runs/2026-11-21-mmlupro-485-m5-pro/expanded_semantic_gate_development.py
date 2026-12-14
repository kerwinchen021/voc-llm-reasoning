"""Fit a development-only fallback gate using confidence and frozen hidden states."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import portable_voc

SUFFIX = (
    "\nWrite the missing calculation before choosing an option. In two or three short lines, "
    "substitute the quantities and check the calculation. Then give the matching numerical value "
    r"in \boxed{}. "
)
TARGET = "short-128"
FALLBACK = "original70"
FRACTIONS = (.10, .15, .20, .25, .30, .35, .40)
BATCH = 8
PROJECTION_WIDTH = 24
FEATURE_REPR_SIZE = 2 * PROJECTION_WIDTH


def fold(q):
    return int.from_bytes(sha256(("guided-conf-v1|" + q).encode()).digest()[:4], "big") % 5


def confidence_batch(backend, cases):
    import mlx.core as mx

    maximum = max(len(prefix) + len(answer) for prefix, answer in cases)
    rows = [prefix + answer + [0] * (maximum - len(prefix) - len(answer)) for prefix, answer in cases]
    take_row, take_position, take_token, widths = [], [], [], []
    for index, (prefix, answer) in enumerate(cases):
        tail = min(12, len(answer))
        take_row.extend([index] * tail)
        take_position.extend(range(len(prefix) + len(answer) - tail - 1, len(prefix) + len(answer) - 1))
        take_token.extend(answer[-tail:])
        widths.append(tail)
    net = backend.model
    encoded = net.model(mx.array(rows))
    hidden = encoded[mx.array(take_row), mx.array(take_position)]
    prefix_end = mx.array([len(prefix)-1 for prefix, _ in cases])
    answer_end = mx.array([len(prefix)+len(answer)-1 for prefix, answer in cases])
    points = encoded[mx.arange(len(cases)), prefix_end].astype(mx.float32)
    endings = encoded[mx.arange(len(cases)), answer_end].astype(mx.float32)
    rng = np.random.default_rng(384097)
    projector = mx.array(rng.normal(0, 1 / np.sqrt(points.shape[-1]),
                                    size=(points.shape[-1], PROJECTION_WIDTH)).astype(np.float32))
    vectors = np.concatenate((np.asarray(points @ projector), np.asarray(endings @ projector)), axis=1)
    logits = net.model.embed_tokens.as_linear(hidden) if net.args.tie_word_embeddings else net.lm_head(hidden)
    logits = logits.astype(mx.float32)
    picked = logits[mx.arange(len(take_row)), mx.array(take_token)]
    logp = np.asarray(picked - mx.logsumexp(logits, axis=-1))
    regret = np.asarray(mx.max(logits, axis=-1) - picked)
    offset = 0
    output = []
    for index, width in enumerate(widths):
        p, r = logp[offset:offset + width], regret[offset:offset + width]
        output.append([float(p.mean()), float(p.min()), float(r.mean()), float(r.max()), *vectors[index].tolist()])
        offset += width
    return output


def summarize(records, mask, do_fallback):
    by_seed = {}
    ix = np.flatnonzero(mask)
    for seed in sorted({records[i]["seed"] for i in ix}):
        take = [i for i in ix if records[i]["seed"] == seed]
        n = len(take)
        original_hits = sum(records[i]["original_correct"] for i in take)
        original_tokens = sum(records[i]["original_tokens"] for i in take)
        hits = sum(records[i]["original_correct"] if do_fallback[i] else records[i]["short_correct"] for i in take)
        tokens = sum(records[i]["short_tokens"] + do_fallback[i] * records[i]["original_tokens"] for i in take)
        by_seed[seed] = {
            "questions": n, "accuracy_delta_pp": 100 * (hits - original_hits) / n,
            "generation_saving_pct": 100 * (1 - tokens / original_tokens),
            "fallback": sum(int(do_fallback[i]) for i in take),
        }
    return by_seed


def fit(x, y, train, test):
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.)
    xt, xv = (x[train] - mean) / scale, (x[test] - mean) / scale
    center = y[train].mean()
    weights = np.linalg.solve(xt.T @ xt + 16 * np.eye(xt.shape[1]), xt.T @ (y[train] - center))
    return xv @ weights + center


def assess(records):
    folds = np.array([fold(row["id"]) for row in records])
    x = np.array([row["features"] for row in records])
    y = np.array([row["original_correct"] - row["short_correct"] for row in records])
    scores = np.zeros(len(y))
    decision_by_fraction = {f: np.zeros(len(y), dtype=bool) for f in FRACTIONS}
    for outer in range(5):
        hold = folds == outer
        fit_mask = ~hold
        all_mask = np.ones(len(y), dtype=bool)
        model = fit(x, y, fit_mask, all_mask)
        scores[hold] = model[hold]
        for f in FRACTIONS:
            cut = np.quantile(model[fit_mask], 1 - f)
            decision_by_fraction[f][hold] = model[hold] >= cut
    metrics = {f: summarize(records, np.ones(len(y),dtype=bool), decisions)
               for f, decisions in decision_by_fraction.items()}
    correlation = float(np.corrcoef(scores, y)[0, 1]) if np.std(scores) > 0 else 0.
    return {
        "scope": "Question-grouped out-of-fold development diagnostics. All fallback generations are charged after the paid short attempt. Rules and their printed results require separate validation; offline confidence replay has no measured end-to-end deployment time.",
        "observations": len(records),
        "correlation_with_observed_fallback_gain": correlation,
        "metrics_by_prespecified_fallback_fraction": metrics,
        "passing_development_fractions": [
            f for f, m in metrics.items()
            if all(v["accuracy_delta_pp"] >= .10 and v["generation_saving_pct"] >= 50 for v in m.values())
        ],
    }


def main(source, out):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.short_path import complete_state_input
    from voc_controller.state import State, verification

    root = base.REG
    lock = portable_voc.hash_file(root)
    plan = portable_voc.verify_inputs(root, lock)
    guided = json.loads((source / "PLAN.json").read_text())
    if guided["source_registration_sha256"] != lock:
        raise ValueError("Pilot and reference registration differ")
    out.mkdir(parents=True, exist_ok=False)
    (out / "PLAN.json").write_text(json.dumps({
        "guided_plan_sha256": portable_voc.hash_file(source / "PLAN.json"),
        "code_sha256": portable_voc.hash_file(Path(__file__)), "depth": 128, "fractions": FRACTIONS,
        "source_registration_sha256": lock, "training": "Ridge on paired fallback gain with 24-dimensional fixed projections of prefix and last-answer hidden states; evaluated by held question folds.",
    }, indent=2) + "\n")
    backend, _, bank = base.parent.prior.factory.backend_for(root, plan)
    suffix = backend.encode(SUFFIX)
    records = []
    for path in sorted(source.glob("[0-9][0-9]-*.json")):
        saved = json.loads(path.read_text())
        rows = []
        pending = []
        cases = []
        for a, b in zip(saved["arms"][TARGET]["rows"], saved["arms"][FALLBACK]["rows"], strict=True):
            assert (a["problem_id"], a["seed"]) == (b["problem_id"], b["seed"])
            q = bank[a["problem_id"]]
            first = a["first"] or {}
            token_ids = first.get("token_ids", [])
            state = State.from_dict(a["prefix"])
            proof = verification(state.text + "\n" + first.get("text", ""))
            row = {
                "id": q.id, "seed": a["seed"], "original_tokens": b["output_tokens"],
                "original_correct": int(b["correct"]), "short_tokens": a["output_tokens"],
                "short_correct": int(a["correct"]),
                "features": [float(len(q.question)), float(sum(c.isdigit() for c in q.question)),
                    float(len(token_ids)), float(bool(proof and proof["valid"])),
                    float(a["restart"] is not None), float(not token_ids)] + [0.] * (4 + FEATURE_REPR_SIZE),
            }
            if token_ids:
                cases.append((complete_state_input(backend, state) + suffix, token_ids))
                pending.append(row)
            rows.append(row)
        if cases:
            for row, scores in zip(pending, confidence_batch(backend, cases), strict=True):
                row["features"][-(4 + FEATURE_REPR_SIZE):] = scores
        records.extend(rows)
    if len({(r["id"], r["seed"]) for r in records}) != len(records):
        raise ValueError("Duplicate pilot state")
    (out / "RECORDS.json").write_text(json.dumps(records, indent=2) + "\n")
    result = assess(records)
    (out / "AUDIT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
