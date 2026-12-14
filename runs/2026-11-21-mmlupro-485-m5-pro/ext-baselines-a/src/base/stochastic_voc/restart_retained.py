"""Cross-fit all-action choice rules with a finite RESTART surcharge."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from stochastic_voc.budget_online import load_plan
from stochastic_voc.budget_online_analysis import audit_budget, contrast, point
from stochastic_voc.budget_workload_diagnostic import ROOT, read
from stochastic_voc.cost_prediction import fit_cost, predict_cost
from stochastic_voc.data import digest, write
from stochastic_voc.scale_study import BASELINE, SOURCE as PRIOR_DATA
from stochastic_voc.stop_uplift import BUDGET, COST_SPEC, ONLINE_PLAN, ONLINE_RAW, archived_online_records
from voc_controller.model import Controller
from voc_controller.pipeline import read_jsonl
from voc_controller.state import ACTIONS, State, features, verification


V3 = Path('outputs/stochastic-development-v3-cloud/retrieved/outputs/stochastic-development-v3/collection320-r4')
DESIGN = Path('research/stochastic_voc/RESTART_RETAINED_PROTOCOL.md')
MODELS = ('prefix', 'frozen_q')
PRICES = (.05, .10, .20, .35, .50, .75, 1., 1.5)
SURCHARGES = (0., .02, .05, .10)
UNCERTAINTY = (0., 1.)


def checked_source(folder, audit, model_identity, panel):
    manifest = read(folder / 'manifest.json')
    assert manifest['status'] == audit['status'].replace('passed', 'complete')
    for filename, expected in audit['source_hashes'].items():
        assert digest(folder / filename) == expected, filename
    assert {k: manifest['model'][k] for k in model_identity} == model_identity
    settings = manifest['settings']
    assert settings['remaining_tokens'] == BUDGET and settings['checkpoints'] == [256]
    assert settings['step_tokens'] == 512 and settings['actions'] == list(ACTIONS)
    assert manifest['verification_protocol'] == 2 and manifest['run_config']['answer_budget'] == 4096
    states = [{**r, 'panel': panel} for r in read_jsonl(folder / 'states.jsonl')]
    assert len({r['state_id'] for r in states}) == audit['questions'] == len(states)
    outcomes = defaultdict(list)
    for roll in read_jsonl(folder / 'rollouts.jsonl'):
        assert roll['cost']['complete'] and not roll['fixture_only']
        outcomes[roll['state_id'], roll['action']].append(roll)
    assert len(outcomes) * settings['repeats'] == audit['rollouts']
    assert set(outcomes) == {(r['state_id'], a) for r in states for a in r['eligible']}
    for values in outcomes.values():
        assert sorted(r['repeat'] for r in values) == list(range(settings['repeats']))
    return states, outcomes


def vectors(item, prior):
    state = State.from_dict(item['state'])
    raw = features(state)
    claim = verification(state.text)
    base = raw + [float(claim is not None and claim['valid'])]
    preds = prior.predict(raw, item['eligible'])
    assert set(preds) == set(item['eligible'])
    stop = preds['STOP']['mean']
    warm = [x for a in ACTIONS[1:] for x in (
        [preds[a]['mean'] - stop, preds[a]['std']] if a in preds else [0., 0.])]
    return base, base + warm


def fit_quality(x, expected, questions):
    counts = Counter(questions)
    weights = np.asarray([1. / counts[q] for q in questions])
    mu = np.average(x, weights=weights, axis=0)
    scale = np.sqrt(np.average((x - mu)**2, weights=weights, axis=0))
    scale[scale < 1e-8] = 1.
    design = np.column_stack([np.ones(len(x)), (x - mu) / scale])
    heads = {}
    for i, action in enumerate(ACTIONS[1:], start=1):
        valid = np.isfinite(expected[:, i, 0])
        xv, w = design[valid], weights[valid]
        delta = expected[valid, i, 0] - expected[valid, 0, 0]
        inverse = np.linalg.inv(xv.T @ (w[:, None] * xv) + 16 * np.eye(xv.shape[1]))
        coef = inverse @ (xv.T @ (w * delta))
        residual = float(np.average((delta - xv @ coef)**2, weights=w)) ** .5
        heads[action] = dict(coef=coef.tolist(), information_inverse=inverse.tolist(), residual=residual)
    return dict(mean=mu.tolist(), scale=scale.tolist(), heads=heads)


def score_quality(model, x):
    design = np.column_stack([np.ones(len(x)), (x - model['mean']) / model['scale']])
    quality = np.zeros((len(x), len(ACTIONS)))
    spread = np.zeros_like(quality)
    for i, action in enumerate(ACTIONS[1:], start=1):
        head = model['heads'][action]
        quality[:, i] = np.clip(design @ head['coef'], -1., 1.)
        curvature = np.sum((design @ head['information_inverse']) * design, axis=1)
        spread[:, i] = head['residual'] * np.sqrt(np.maximum(0., curvature))
    return quality, spread


def full_costs(model, rows):
    return np.asarray([[len(r['state']['reasoning']) + predict_cost(model, r, a)
                         if a in r['eligible'] else np.inf for a in ACTIONS] for r in rows])


def choices(quality, deviation, cost, price, restart_surcharge, uncertainty):
    score = quality - uncertainty * deviation - price * (cost - cost[:, :1]) / 1024.
    score[:, ACTIONS.index('RESTART')] -= restart_surcharge
    return np.argmax(score, axis=1)


def actual_metrics(rows, group):
    counts = np.full((len(rows), len(ACTIONS), 2), np.nan)
    for i, r in enumerate(rows):
        for a in r['eligible']:
            branch = group[r['state_id'], a]
            counts[i, ACTIONS.index(a)] = [
                np.mean([float(x['correct']) for x in branch]),
                len(r['state']['reasoning']) + np.mean([x['cost']['generated_tokens'] for x in branch])]
    return counts


def paired(rows, left, right):
    keys = [r['state']['problem_id'] for r in rows]
    weights = np.asarray([1. / Counter(keys)[q] for q in keys])
    candidate = np.average(left, weights=weights, axis=0)
    baseline = np.average(right, weights=weights, axis=0)
    return dict(accuracy=float(candidate[0]), output=float(candidate[1]),
                original_accuracy=float(baseline[0]), original_output=float(baseline[1]),
                accuracy_difference=float(candidate[0] - baseline[0]),
                output_saving=float(1 - candidate[1] / baseline[1]))


def run(output):
    if output.exists():
        raise FileExistsError(output)
    old_q = read(BASELINE)
    prior = Controller(old_q)
    assert digest(BASELINE) == read(ROOT / 'GLOBAL_REFERENCE.json')['original_checkpoint_sha256']
    v6 = Path(read(ROOT / 'RUN.json')['source'])
    audit = read(v6 / 'AUDIT.json')
    assert audit['status'] == 'passed'
    b4608 = next(x for x in audit['budgets'] if x['budget'] == BUDGET)
    identity_keys = ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype')
    identity = {k: old_q['collection_manifest']['model'][k] for k in identity_keys}
    v3_rows, groups = checked_source(V3, read(V3 / 'AUDIT.json'), identity, 'v3')
    v6_rows, additional = checked_source(v6 / 'B4608', {**b4608, 'status': 'passed'}, identity, 'v6')
    assert not groups.keys() & additional.keys()
    groups.update(additional)
    rows = v3_rows + v6_rows
    train = [r for r in rows if r['partition'] == 'train']
    dev = [r for r in rows if r['partition'] == 'validation']
    key = lambda r: r['state']['problem_id']
    normal = lambda r: ' '.join(r['state']['question'].casefold().split())
    assert len(train) == 352 and len({key(r) for r in train}) == 256 and len(dev) == 96
    assert not {key(r) for r in train} & {key(r) for r in dev}
    assert not {normal(r) for r in rows} & {normal(r) for r in read_jsonl(PRIOR_DATA / 'states.jsonl')}
    question_order = sorted({key(r) for r in train}, key=lambda q: hashlib.sha256(
        ('restart-retained-v1|' + q).encode()).digest())
    folds = {q: index % 5 for index, q in enumerate(question_order)}
    fold_ids = np.asarray([folds[key(r)] for r in train])
    actual = actual_metrics(train, groups)
    indices = np.arange(len(train))
    greedy = [ACTIONS.index(prior.choose(State.from_dict(r['state']), r['eligible'], False)[0]) for r in train]
    ref = actual[indices, greedy]
    pairs = list(zip(*(vectors(r, prior) for r in train)))
    x = {family: np.asarray(values) for family, values in zip(MODELS, pairs, strict=True)}
    outputs = {name: (np.zeros(actual.shape[:2]), np.zeros(actual.shape[:2])) for name in MODELS}
    cost = np.zeros(actual.shape[:2])
    for fold in range(5):
        fitting, held = fold_ids != fold, fold_ids == fold
        input_rows = [r for r, yes in zip(train, fitting, strict=True) if yes]
        held_rows = [r for r, yes in zip(train, held, strict=True) if yes]
        cm = fit_cost(input_rows, groups, COST_SPEC)
        cost[held] = full_costs(cm, held_rows)
        for name in MODELS:
            fm = fit_quality(x[name][fitting], actual[fitting], [key(r) for r in input_rows])
            outputs[name][0][held], outputs[name][1][held] = score_quality(fm, x[name][held])
    panels = {p: np.asarray([r['panel'] == p for r in train]) for p in ('v3', 'v6')}
    menu = []
    for order, (name, price, surcharge, risk) in enumerate(product(MODELS, PRICES, SURCHARGES, UNCERTAINTY)):
        decision = choices(*outputs[name], cost, price, surcharge, risk)
        data = actual[indices, decision]
        overall = paired(train, data, ref)
        stability = {p: float(np.mean(data[mask, 0] - ref[mask, 0])) for p, mask in panels.items()}
        menu.append(dict(order=order, family=name, price=price, restart_surcharge=surcharge,
            uncertainty_weight=risk, **overall, panel_accuracy_difference=stability,
            restart_selections=int(np.count_nonzero(decision == ACTIONS.index('RESTART')))))
    admissible = [r for r in menu if r['restart_selections'] > 0]
    cheap = [r for r in admissible if r['output_saving'] >= .10]
    passed = [r for r in cheap if r['accuracy_difference'] >= .001 - 1e-12
              and min(r['panel_accuracy_difference'].values()) >= -1e-12]
    ranking = lambda r: (-r['accuracy'], r['output'], r['order'])
    recipe = min(passed or cheap, key=ranking) if (passed or cheap) else min(
        admissible, key=lambda r: (r['output'], -r['accuracy'], r['order']))
    family = recipe['family']
    fm = fit_quality(x[family], actual, [key(r) for r in train])
    cm = fit_cost(train, groups, COST_SPEC)
    sealed = dict(protocol_sha256=digest(DESIGN), code_sha256=digest(__file__),
        original_q_sha256=digest(BASELINE), archive_audits={
            'v3': digest(V3 / 'AUDIT.json'), 'v6': digest(v6 / 'AUDIT.json')},
        train_questions=len(folds), training_prefixes=len(train), question_folds=folds,
        menu=menu, selected=recipe, training_gate=bool(passed), quality=fm, cost=cm,
        original_action_set=list(ACTIONS), deployed=False)
    write(output / 'FROZEN.json', sealed)

    def apply(examples):
        feature_index = MODELS.index(family)
        vector = np.asarray([vectors(r, prior)[feature_index] for r in examples])
        predicted_cost = full_costs(cm, examples)
        act = choices(*score_quality(fm, vector), predicted_cost, recipe['price'],
                      recipe['restart_surcharge'], recipe['uncertainty_weight'])
        return act, predicted_cost[np.arange(len(act)), act]

    held_result = {}
    for panel in ('v3', 'v6'):
        held_rows = [r for r in dev if r['panel'] == panel]
        decision, predicted = apply(held_rows)
        observed = actual_metrics(held_rows, groups)
        ref_i = [ACTIONS.index(prior.choose(State.from_dict(r['state']), r['eligible'], False)[0]) for r in held_rows]
        idx = np.arange(len(held_rows))
        selected = observed[idx, decision]
        held_result[panel] = dict(questions=len(held_rows), **paired(held_rows, selected, observed[idx, ref_i]),
            expected_action_cost_wape=float(np.abs(predicted - selected[:, 1]).sum() / selected[:, 1].sum()),
            action_counts=dict(Counter(ACTIONS[i] for i in decision)))

    plan, adapters, costs, configs = load_plan(ONLINE_PLAN, digest(ONLINE_PLAN))
    items, rollouts, stored = audit_budget(ONLINE_RAW / f'B{BUDGET}', BUDGET, plan, adapters, costs, configs)
    assert not {key(r) for r in items} & {key(r) for r in rows}
    assert not {normal(r) for r in items} & {normal(r) for r in rows}
    enriched = [{**r, 'features': features(State.from_dict(r['state']))} for r in items]
    decision, predicted = apply(enriched)
    forks = {(r['state_id'], r['action']): r for r in rollouts}
    chosen = [ACTIONS[i] for i in decision]
    candidate = archived_online_records(items, forks, chosen)
    records_by_policy = {(r['state_id'], r['group']): r['action'] for r in stored}
    controls = {}
    for group in ('original70_greedy', *(f'B4608_fixed_{a}' for a in ACTIONS)):
        actions = [records_by_policy[r['state_id'], group] for r in items]
        controls[group] = archived_online_records(items, forks, actions)
    observed = np.asarray([r['full_generated_tokens'] for r in candidate])
    result = dict(utc=datetime.now(timezone.utc).isoformat(), frozen_sha256=digest(output / 'FROZEN.json'),
        held_development=held_result, archived_v49=point(candidate),
        archived_v49_controls={k: point(v) for k, v in controls.items()},
        archived_v49_contrasts={k: contrast(candidate, v) for k, v in controls.items()},
        realized_cost_wape=float(np.abs(predicted - observed).sum() / observed.sum()),
        archived_actions=dict(Counter(chosen)), training_gate=bool(passed), confirmation_used=False,
        new_model_generations=0, timing_scope='Previously recorded path components before policy overhead')
    write(output / 'SUMMARY.json', result)
    print(dict(recipe=recipe, training_gate=bool(passed), v49=result['archived_v49'], held=held_result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
