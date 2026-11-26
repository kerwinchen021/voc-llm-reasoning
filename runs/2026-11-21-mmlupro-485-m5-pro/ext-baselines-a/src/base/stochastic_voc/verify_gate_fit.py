"""Fit the compact VERIFY gate and freeze it before fresh evaluation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate import ORDER, SHORT, VARIANTS, feasible, predict, select, state_vector
from stochastic_voc.verify_gate_bridge import ORIGINAL, ROOT, verify_inputs
from voc_baseline.data import Problem
from voc_controller.pipeline import grade, read_jsonl
from voc_controller.state import State, features


DESIGN = Path('research/stochastic_voc/VERIFY_GATE_DESIGN.md')
OUTPUT = Path('artifacts/stochastic-verify-gate-v1')
PRICES = (0., .125, .25, .5, 1., 2.)
MIN_GAIN = (-.06, -.02, 0., .025)
VERIFY_MARGIN = (-.025, 0., .025)
RIDGES = (12., 48.)


def gated_choice(gain, cost, greedy, recipe):
    supported = {v: value for v, value in gain.items()
                 if v == greedy or value - gain[greedy] >= recipe['min_gain']}
    return select(supported, cost, greedy, recipe)


def gate_decision(frozen, state, allowed, original):
    started = time.perf_counter()
    gain, cost, greedy = predict(frozen['model'], state, allowed, original)
    chosen = gated_choice(gain, cost, greedy, frozen['recipe'])
    return dict(action=VARIANTS[chosen][0], variant=chosen, greedy=greedy,
                gain_predictions={v: gain[v] - gain[greedy] for v in gain}, token_predictions=cost,
                predicted_selected_full_tokens=cost[chosen], controller_s=time.perf_counter() - started)


def load_bridge(raw, path):
    sha = digest(path)
    plan = verify_inputs(path, sha)
    manifest = json.loads((raw / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['errors'] or not manifest['training_only']
            or manifest['confirmation_generated'] or manifest['registration_sha256'] != sha
            or manifest['completed_states'] != plan['n_questions']):
        raise ValueError('A complete audited training bridge is required')
    rows = read_jsonl(path.with_name(plan['questions_file']))
    observed = read_jsonl(raw / 'rollouts.jsonl')
    rolls = {(r['state_id'], r['variant']): r for r in observed}
    expected = {(item['state_id'], v) for item in rows for v in feasible(item['eligible']) if v in SHORT}
    assert set(rolls) == expected and len(observed) == len(expected) == manifest['completed_forks']
    adapter = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    fallback = Counter()
    result = []
    for item in rows:
        state = State.from_dict(item['state'])
        assert state.id == item['state_id']
        problem = Problem(state.problem_id, state.question, item['gold'], item['grader'])
        outcome = {}
        for variant in feasible(item['eligible']):
            if variant in SHORT:
                row = rolls[state.id, variant]
                assert row['cost']['complete'] and row['cost']['generated_tokens'] <= state.remaining
                regrade = grade(dict(row), problem)
                assert regrade['correct'] == row['correct'] and regrade['status'] == row['status']
                if row['cost']['inference_calls'] > (1 if variant == 'STOP_SHORT' else 2):
                    fallback[variant] += 1
                outcome[variant] = (float(row['correct']), row['cost']['generated_tokens'])
            else:
                old = item['historical'][variant]
                outcome[variant] = (float(np.mean([r['correct'] for r in old])),
                                    float(np.mean([r['tokens'] for r in old])))
        x, greedy = state_vector(state, item['eligible'], adapter)
        result.append(dict(state=state, allowed=item['eligible'], x=x, raw=features(state), greedy=greedy,
                           outcome=outcome, weight=item['sample_weight']))
    return result, adapter, dict(
        registration_sha256=sha, rollouts_sha256=digest(raw/'rollouts.jsonl'),
        manifest_sha256=digest(raw/'manifest.json'), compact_fallbacks=dict(fallback))


def standardize(x, weights):
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=weights))
    return mean, np.where(scale > 1e-8, scale, 1.)


def ridge(x, y, w, alpha):
    p = np.eye(x.shape[1]) * alpha
    p[0, 0] = 0.
    return np.linalg.solve(x.T @ (w[:, None] * x) + p, x.T @ (w * y))


def cost_head(x, y, w, alpha):
    log = np.log1p(y)
    coef = ridge(x, log, w, alpha)
    return coef.tolist(), float(np.average(np.exp(log - x @ coef), weights=w))


def fit(rows, alpha):
    weights = np.asarray([r['weight'] for r in rows])
    x = np.asarray([r['x'] for r in rows])
    raw = np.asarray([r['raw'] for r in rows])
    mean, scale = standardize(x, weights)
    cost_mean, cost_scale = standardize(raw, weights)
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    cost_design = np.c_[np.ones(len(x)), (raw - cost_mean) / cost_scale]
    gain = {}
    short_cost, full_cost = {}, {}
    for variant in ORDER:
        idx = [i for i, r in enumerate(rows) if variant in r['outcome']]
        if not idx:
            raise ValueError(f'Training fold has no states for {variant}')
        difference = np.asarray([rows[i]['outcome'][variant][0] - rows[i]['outcome'][rows[i]['greedy']][0] for i in idx])
        cost = np.asarray([rows[i]['outcome'][variant][1] for i in idx])
        gain[variant] = ridge(design[idx], difference, weights[idx], alpha).tolist()
        features_x = design if variant in SHORT else cost_design
        coef, smear = cost_head(features_x[idx], cost, weights[idx], 60.)
        if variant in SHORT:
            short_cost[variant] = dict(coef=coef, smear=smear)
        else:
            full_cost[variant] = dict(beta=coef, smear=smear)
    return dict(mean=mean.tolist(), scale=scale.tolist(), gain=gain, short_cost=short_cost,
                full_cost=dict(mean=cost_mean.tolist(), scale=cost_scale.tolist(), heads=full_cost,
                               spec=dict(family='log_ridge', alpha=60.)))


def score(rows, choices, predictions):
    weight = np.asarray([r['weight'] for r in rows])
    chosen = np.asarray([r['outcome'][a] for r, a in zip(rows, choices, strict=True)])
    original = np.asarray([r['outcome'][r['greedy']] for r in rows])
    prefixes = np.asarray([len(r['state'].reasoning) for r in rows])
    output = prefixes + chosen[:, 1]
    original_output = np.average(prefixes + original[:, 1], weights=weight)
    error = np.abs(output - np.asarray([p[a] for p, a in zip(predictions, choices, strict=True)]))
    gain = chosen[:, 0] - original[:, 0]
    return dict(accuracy=float(np.average(chosen[:, 0], weights=weight)),
                original_accuracy=float(np.average(original[:, 0], weights=weight)),
                accuracy_difference=float(np.average(gain, weights=weight)),
                output=float(np.average(output, weights=weight)), original_output=float(original_output),
                output_saving=float(1. - np.average(output, weights=weight)/original_output),
                selected_token_wape=float(np.dot(weight, error)/np.dot(weight, output)),
                action_counts=dict(Counter(choices)), gaining_questions=int(np.count_nonzero(gain > 0)),
                losing_questions=int(np.count_nonzero(gain < 0)))


def fold_assignment(rows):
    folds = np.full(len(rows), -1, dtype=int)
    for verify in (False, True):
        strata = [i for i, r in enumerate(rows) if ('VERIFY' in r['allowed']) == verify]
        ranked = sorted(strata, key=lambda i: hashlib.sha256(
            f"verify-gate-five-fold|{rows[i]['state'].problem_id}".encode()).digest())
        folds[ranked] = np.arange(len(ranked)) % 5
    assert np.all(folds >= 0)
    return folds


def train(raw, output):
    if output.exists():
        raise FileExistsError(output)
    rows, adapter, audit = load_bridge(raw, ROOT/'REGISTRATION.json')
    folds = fold_assignment(rows)
    candidates = []
    for alpha in RIDGES:
        oof = {}
        for fold in range(5):
            model = fit([r for i, r in enumerate(rows) if folds[i] != fold], alpha)
            oof.update({i: predict(model, r['state'], r['allowed'], adapter)
                        for i, r in enumerate(rows) if folds[i] == fold})
        costs = [oof[i][1] for i in range(len(rows))]
        for price, min_gain, margin in product(PRICES, MIN_GAIN, VERIFY_MARGIN):
            recipe = dict(kind='priced', alpha=alpha, price=price, min_gain=min_gain, margin=margin)
            picks = [gated_choice(*oof[i], recipe) for i in range(len(rows))]
            metrics = score(rows, picks, costs)
            per_fold = []
            for fold in range(5):
                idx = np.flatnonzero(folds == fold)
                per_fold.append(score([rows[i] for i in idx], [picks[i] for i in idx], [costs[i] for i in idx]))
            candidates.append(dict(recipe=recipe, metrics=metrics, folds=per_fold))
    acceptable = [c for c in candidates if c['metrics']['accuracy_difference'] >= .001 - 1e-12]
    if acceptable:
        chosen = min(acceptable, key=lambda c: (c['metrics']['output'], -c['metrics']['accuracy']))
    else:
        chosen = min(candidates, key=lambda c: (-c['metrics']['accuracy'], c['metrics']['output']))
    recipe = chosen['recipe']
    weights = [r['weight'] for r in rows]
    prefix_floor = float(np.average([len(r['state'].reasoning) for r in rows], weights=weights))
    write(output/'FROZEN.json', dict(utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=digest(DESIGN), code_sha256=digest(__file__), original_sha256=adapter.sha256,
        bridge_audit=audit, training_questions=len(rows), recipe=recipe, model=fit(rows, recipe['alpha']),
        out_of_fold=chosen['metrics'], fold_metrics=chosen['folds'], feasible_training_recipes=len(acceptable),
        errors_from_new_test_used=False, prefix_token_floor=prefix_floor, action_menu=list(VARIANTS)))
    write(output/'CROSS_FIT.json', dict(candidates=candidates, folds={
        r['state'].problem_id: int(fold) for r, fold in zip(rows, folds, strict=True)}))
    print(json.dumps(dict(recipe=recipe, out_of_fold=chosen['metrics'], passing=len(acceptable)), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('raw', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    train(args.raw, args.output)
