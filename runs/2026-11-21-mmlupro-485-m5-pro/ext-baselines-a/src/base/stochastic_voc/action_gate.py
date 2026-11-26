"""Fit a separate action gate to paired, independently acquired continuations."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import draw_action
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_fit import ridge, standardize
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.state import ACTIONS, State, features, verification


JOB = "action-gate-v1"
ROOT = Path("research/stochastic_voc") / JOB
PRIOR = Path("research/stochastic_voc/matched-randomness-v1/REGISTRATION.json")
AUDIT_ROOT = Path("outputs/stochastic-matched-randomness-v1-shared-61324302")
DEVELOPMENT = (
    AUDIT_ROOT / "retrieved/outputs/stochastic-matched-randomness-v1",
    Path("outputs/stochastic-matched-randomness-v1-metal/raw"),
)
COEFFICIENTS = (
    "q_margin_vs_greedy", "absolute_q", "q_sd", "greedy_is_stop", "greedy_is_continue",
    "greedy_is_verify", "greedy_is_restart", "prefix_has_false_equation",
    "question_chars", "reasoning_chars", "digit_count", "equal_count", "uncertainty_count",
)
ALPHAS = (12, 48, 192)
TEMPERATURE = .015
NEAR_TIE = .025
PRICE = (.2, .35, .5, 1., 2.)
DOWNGRADE_MARGIN = (-.04, -.02, 0., .02)
VERIFY_MARGIN = (.02, .04, .06)
CHEAP_ACTION = ("STOP", "VERIFY")


def causal_features(adapter, state, allowed):
    greedy, q, estimates, _ = adapter.predict(state, allowed)
    claim = verification(state.text)
    original = features(state)
    common = [
        *(float(greedy == action) for action in ACTIONS),
        float(claim is not None and not claim["valid"]),
        *(original[i] for i in (2, 3, 4, 5, 7)),
    ]
    vectors = {action: [q[action] - q[greedy], q[action], estimates[action]["std"], *common]
               for action in allowed}
    return greedy, vectors


def development_rows(paths, adapter):
    rows, pinned = [], {}
    for path in paths:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["errors"] or manifest["fixture_only"]:
            raise ValueError("Development source has no complete non-fixture archive")
        for filename in ("manifest.json", "commitments.jsonl", "batches.jsonl"):
            pinned[str(path / filename)] = digest(path / filename)
        commitments = read_jsonl(path / "commitments.jsonl")
        batches = read_jsonl(path / "batches.jsonl")
        for choice, result in zip(commitments, batches, strict=True):
            assert (choice["group"], choice["seed"]) == (result["group"], result["seed"])
            if not result["reference"]:
                continue
            branches = defaultdict(list)
            for branch in result["reference"]:
                assert branch["cost"]["complete"] and branch["status"] not in (
                    "runtime_error", "grading_error", "unresolved_gold"
                )
                branches[branch["index"], branch["action"]].append(branch)
            for index, raw in enumerate(choice["states"]):
                state = State.from_dict(raw)
                allowed = choice["allowed"][index]
                greedy, vectors = causal_features(adapter, state, allowed)
                assert greedy == choice["choices"]["greedy"][index]["action"]
                outcomes = {}
                for action in allowed:
                    records = branches[index, action]
                    assert len(records) == 2 and {r["state_id"] for r in records} == {state.id}
                    assert {r["seed"] for r in records} == set(choice["reference_seeds"][index])
                    outcomes[action] = np.asarray([
                        (float(r["correct"]), r["cost"]["generated_tokens"]) for r in records
                    ])
                rows.append((state, greedy, vectors, outcomes))
    assert len({state.problem_id for state, *_ in rows}) == len(rows)
    return rows, pinned


def fit_heads(rows, alpha):
    artifact = {}
    for action in ACTIONS:
        subset = [row for row in rows if action in row[2]]
        effects = [row for row in subset if action != row[1]]
        if not subset:
            continue
        x = np.asarray([v[action] for _, _, v, _ in subset])
        weights = np.ones(len(x))
        mean, scale = standardize(x, weights)
        design = np.column_stack([weights, (x - mean) / scale])
        costs = np.asarray([o[action][:, 1].mean() / 1024 for _, _, _, o in subset])
        cost = ridge(design, costs, weights, alpha)
        gain = None
        if len(effects) >= 8:
            ix = [i for i, row in enumerate(subset) if action != row[1]]
            delta = np.asarray([(o[action][:, 0]-o[g][:, 0]).mean() for _, g, _, o in effects])
            gain = ridge(design[ix], delta, weights[ix], alpha).tolist()
        artifact[action] = dict(mean=mean.tolist(), scale=scale.tolist(), cost=cost.tolist(),
                                gain=gain, cost_n=len(subset), paired_n=len(effects))
    return artifact


def forecasts(heads, vectors, greedy, remaining):
    gain, cost = {}, {}
    for action, vector in vectors.items():
        head = heads.get(action)
        if head is None:
            continue
        design = np.r_[1., (np.asarray(vector) - head["mean"]) / head["scale"]]
        cost[action] = float(np.clip(np.dot(design, head["cost"]) * 1024, 0, remaining))
        if action == greedy:
            gain[action] = 0.
        elif head["gain"] is not None:
            gain[action] = float(np.clip(np.dot(design, head["gain"]), -1, 1))
    return gain, cost


def action_scores(greedy, gain, costs, recipe):
    scores = {greedy: 0.}
    if greedy not in costs:
        return scores
    for action, delta in gain.items():
        if action == greedy:
            continue
        cost_change = costs[action] - costs[greedy]
        threshold = recipe["upgrade_margin"]
        if greedy == "CONTINUE" and action == "STOP" and cost_change < 0:
            threshold = recipe["downgrade_margin"]
        if action == "VERIFY":
            threshold = recipe["verify_margin"]
        if recipe["mode"] == "continue_and_verify" and action not in CHEAP_ACTION:
            continue
        if action == "STOP" and greedy != "CONTINUE" and recipe["mode"] == "continue_and_verify":
            continue
        if delta >= threshold:
            scores[action] = delta - recipe["price"] * cost_change / 1024
    return scores


def policy_distribution(scores, greedy, randomized):
    best = max(scores, key=lambda a: (scores[a], a == greedy))
    if not randomized:
        return {a: float(a == best) for a in scores}
    supported = {a: np.exp((s - scores[best]) / TEMPERATURE)
                 for a, s in scores.items() if scores[best] - s <= NEAR_TIE}
    total = sum(supported.values())
    return {a: float(supported.get(a, 0) / total) for a in scores}


def decide(gate, adapter, state, allowed, randomized=False):
    greedy, vectors = causal_features(adapter, state, allowed)
    gain, costs = forecasts(gate["heads"], vectors, greedy, state.remaining)
    scores = action_scores(greedy, gain, costs, gate["recipe"])
    probabilities = policy_distribution(scores, greedy, randomized)
    seed = derived_seed(state.prefix_seed, state.id, JOB + "-gate")
    action = draw_action(probabilities, random.Random(seed))
    return dict(action=action, greedy=greedy, allowed=list(allowed), scores=scores,
                probabilities=probabilities, estimated_accuracy_delta=gain,
                predicted_full_tokens={a: c + len(state.reasoning) for a, c in costs.items()})


def evaluate(development, recipe):
    changes, counts = [], Counter()
    for state, greedy, outcomes, gain, cost in development:
        scores = action_scores(greedy, gain, cost, recipe)
        selected = max(scores, key=lambda a: (scores[a], a == greedy))
        counts[f"{greedy}->{selected}"] += 1
        reference = outcomes[greedy].mean(axis=0)
        change = outcomes[selected].mean(axis=0) - reference
        changes.append((change[0], change[1], reference[1]+len(state.reasoning)))
    accuracy, token_delta, baseline_tokens = np.mean(changes, axis=0)
    return dict(recipe=recipe, accuracy_delta=float(accuracy), token_saving=float(-token_delta/baseline_tokens),
                baseline_tokens=float(baseline_tokens), changes=dict(counts))


def train(output):
    plan = json.loads(PRIOR.read_text())
    checkpoint = plan["checkpoint"]
    adapter = FrozenQAdapter(checkpoint["path"], expected_sha256=checkpoint["sha256"])
    rows, pinned = development_rows(DEVELOPMENT, adapter)
    sorted_ids = sorted((r[0].problem_id for r in rows),
                        key=lambda s: sha256(("gate-fold|" + s).encode()).digest())
    folds = {problem_id: i % 5 for i, problem_id in enumerate(sorted_ids)}
    projections, error = {}, {}
    for alpha in ALPHAS:
        oof, cost_truth, cost_error, gain_error = [], [], [], []
        for fold in range(5):
            heads = fit_heads([r for r in rows if folds[r[0].problem_id] != fold], alpha)
            for state, greedy, x, outcomes in rows:
                if folds[state.problem_id] != fold:
                    continue
                gains, costs = forecasts(heads, x, greedy, state.remaining)
                oof.append((state, greedy, outcomes, gains, costs))
                for action, rolls in outcomes.items():
                    truth = rolls.mean(axis=0)
                    full = len(state.reasoning) + truth[1]
                    cost_truth.append(full)
                    cost_error.append(abs(costs[action] + len(state.reasoning) - full))
                    if action in gains and action != greedy:
                        delta = truth[0] - outcomes[greedy][:, 0].mean()
                        gain_error.append((gains[action] - delta) ** 2)
        projections[alpha] = oof
        error[alpha] = dict(gain_mse=float(np.mean(gain_error)),
                            cost_wape=float(np.sum(cost_error) / np.sum(cost_truth)))
    alpha = min(ALPHAS, key=lambda candidate: error[candidate]["gain_mse"] + .25 * error[candidate]["cost_wape"]**2)
    recipes = [dict(price=p, downgrade_margin=r, verify_margin=v, mode=m, upgrade_margin=.04)
               for p, r, v, m in product(PRICE, DOWNGRADE_MARGIN, VERIFY_MARGIN, ("all", "continue_and_verify"))]
    screen = [evaluate(projections[alpha], recipe) for recipe in recipes]
    eligible = [score for score in screen if score["accuracy_delta"] >= .001 and score["token_saving"] > 0]
    winner = max(eligible or screen, key=lambda score: (
        score["token_saving"] if eligible else min(score["accuracy_delta"], 0),
        score["accuracy_delta"] if eligible else score["token_saving"],
    ))
    output.mkdir(parents=True, exist_ok=False)
    frozen = dict(checkpoint=checkpoint, feature_order=COEFFICIENTS, alpha=alpha,
                  heads=fit_heads(rows, alpha), recipe=winner["recipe"],
                  temperature=TEMPERATURE, near_tie=NEAR_TIE, train_question_ids=sorted_ids,
                  source_sha256=pinned, development_only=True, original_q_modified=False)
    write(output / "GATE.json", frozen)
    write(output / "DEVELOPMENT.json", dict(questions=len(rows), action_branches=sum(
        len(draws) for _, _, _, outcomes in rows for draws in outcomes.values()),
        folds=folds, oof_models=error, selected=winner, selected_meets_development_accuracy=bool(eligible),
        grid=screen, fitted_gate_sha256=digest(output / "GATE.json")))
    print(json.dumps(dict(questions=len(rows), alpha=alpha, models=error, selected=winner), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    train(parser.parse_args().train)
