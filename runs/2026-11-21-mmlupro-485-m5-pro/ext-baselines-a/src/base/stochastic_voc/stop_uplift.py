"""Fit a STOP-relative escalation rule and replay its archived action paths."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from pathlib import Path

import numpy as np

from stochastic_voc.budget_online import load_plan
from stochastic_voc.budget_online_analysis import audit_budget, contrast, point
from stochastic_voc.budget_workload_diagnostic import (
    ROOT, means, optimum_fixed, read, reconstructed_actions,
)
from stochastic_voc.cost_prediction import fit_cost, predict_cost
from stochastic_voc.data import digest, write
from stochastic_voc.scale_study import BASELINE
from voc_controller.model import Controller
from voc_controller.pipeline import read_jsonl
from voc_controller.state import ACTIONS, State, features


BUDGET = 4608
PENALTIES = (0., .05, .1, .2, .4, .8)
MARGINS = (0., .05)
DESIGN = Path('research/stochastic_voc/STOP_UPLIFT_PROTOCOL.md')
ONLINE_PLAN = Path('research/stochastic_voc/budget-online-v1/PROTOCOL.json')
ONLINE_RAW = Path('outputs/stochastic-budget-online-v1-shared-61324302-slot2/merged')
COST_SPEC = {'family': 'log_ridge', 'alpha': 100.}


def fit(rows, raw_actions, costs):
    x = np.asarray([r['features'] for r in rows])
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-5] = 1.
    x = np.column_stack([np.ones(len(x)), (x - center) / scale])
    coefs = {}
    for action in ACTIONS[1:]:
        supported = [(i, r['state_id']) for i, r in enumerate(rows) if action in r['eligible']]
        if not supported:
            raise ValueError(f'No fitting examples for {action}')
        xx = x[[i for i, _ in supported]]
        y = np.asarray([np.mean(raw_actions[sid, action][:, 0] - raw_actions[sid, 'STOP'][:, 0])
                        for _, sid in supported])
        coefs[action] = np.linalg.solve(xx.T @ xx + 10. * np.eye(xx.shape[1]), xx.T @ y).tolist()
    return dict(center=center.tolist(), scale=scale.tolist(), uplift=coefs,
                cost=fit_cost(rows, costs, COST_SPEC), fitting_questions=len(rows))


def estimates(model, row):
    xx = np.r_[1., (np.asarray(row['features']) - model['center']) / model['scale']]
    quality = {'STOP': 0.}
    for action in row['eligible']:
        if action != 'STOP':
            quality[action] = float(np.clip(xx @ model['uplift'][action], -1., 1.))
    full_cost = {action: len(row['state']['reasoning']) + predict_cost(model['cost'], row, action)
                 for action in quality}
    return quality, full_cost


def choose(predictions, penalty, margin):
    quality, costs = predictions
    scores = {action: quality[action] - penalty * max(0., costs[action] - costs['STOP']) / 1024
              for action in ACTIONS if action in quality}
    action = max(scores, key=scores.get)
    return action if scores[action] > margin else 'STOP'


def fixed_action(row, action):
    return action if action in row['eligible'] else 'STOP'


def archive_metrics(rows, actions, choices):
    return np.asarray([actions[row['state_id'], action] for row, action in zip(rows, choices, strict=True)])


def economic_contrast(candidate, baseline):
    change = candidate[:, :, 0] - baseline[:, :, 0]
    return dict(accuracy_difference=float(change.mean()),
                repeat_accuracy_differences=change.mean(axis=0).tolist(),
                full_output_saving_fraction=float(1 - candidate[:, :, 1].mean() / baseline[:, :, 1].mean()))


def archived_online_records(items, forks, choices):
    rows = []
    for item, action in zip(items, choices, strict=True):
        state = item['state']
        cost = forks[item['state_id'], action]['cost']
        rows.append(dict(problem_id=state['problem_id'], action=action,
            correct=float(forks[item['state_id'], action]['correct']),
            full_generated_tokens=len(state['reasoning']) + cost['generated_tokens'],
            fresh_latency_component_sum_s=state['prefix_wall_s'] + cost['solver_s'] + item['eligibility_s'],
            input_tokens_submitted=len(state['prompt']) + cost['input_tokens_submitted'],
            inference_calls=1 + cost['inference_calls'], tool_calls=cost['tool_calls'], controller_s=0.))
    return rows


def run(output):
    if output.exists():
        raise FileExistsError(output)
    source = Path(read(ROOT / 'RUN.json')['source'])
    raw_audit = read(source / 'AUDIT.json')
    assert raw_audit['status'] == 'passed'
    assert digest(BASELINE) == read(ROOT / 'GLOBAL_REFERENCE.json')['original_checkpoint_sha256']
    checked = next(row for row in raw_audit['budgets'] if row['budget'] == BUDGET)
    states, actions = reconstructed_actions(source / f'B{BUDGET}', checked)
    rows = sorted(states.values(), key=lambda r: r['state']['problem_id'])
    train = [r for r in rows if r['partition'] == 'train']
    valid = [r for r in rows if r['partition'] == 'validation']
    assert len(train) == 96 and len(valid) == 32 and len(rows) == 128
    action_cost_rows = defaultdict(list)
    for r in read_jsonl(source / f'B{BUDGET}' / 'rollouts.jsonl'):
        action_cost_rows[r['state_id'], r['action']].append(r)
    order = sorted(range(len(train)), key=lambda i: hashlib.sha256(
        ('stop-uplift-v1|' + train[i]['state']['problem_id']).encode()).digest())
    folds = {index: position % 5 for position, index in enumerate(order)}
    oof = {}
    for fold in range(5):
        model = fit([r for i, r in enumerate(train) if folds[i] != fold], actions, action_cost_rows)
        for i, r in enumerate(train):
            if folds[i] == fold:
                oof[i] = estimates(model, r)
    assert len(oof) == len(train)

    baseline = Controller(read(BASELINE))
    def greedy(r):
        return baseline.choose(State.from_dict(r['state']), r['eligible'], conservative=False)[0]

    inc = archive_metrics(train, actions, [greedy(r) for r in train])
    floor = float(inc[:, :, 0].mean()) + .001
    menu = []
    for penalty in PENALTIES:
        for margin in MARGINS:
            chosen = [choose(oof[i], penalty, margin) for i in range(len(train))]
            selected = archive_metrics(train, actions, chosen)
            menu.append(dict(penalty=penalty, margin=margin, **means(selected),
                             **economic_contrast(selected, inc), actions=dict(Counter(chosen))))
    feasible = [r for r in menu if r['accuracy'] >= floor - 1e-12]
    if feasible:
        chosen = min(feasible, key=lambda r: (r['output'], -r['accuracy'], r['penalty'], r['margin']))
    else:
        chosen = min(menu, key=lambda r: (-r['accuracy'], r['output'], r['penalty'], r['margin']))
    fixed_training = [dict(id=action, **means(archive_metrics(
        train, actions, [fixed_action(r, action) for r in train]))) for action in ACTIONS]
    mixture = optimum_fixed(fixed_training, floor)
    model = fit(train, actions, action_cost_rows)
    training_gate = (chosen['accuracy_difference'] >= .001 - 1e-12
                     and min(chosen['repeat_accuracy_differences']) >= -1e-12
                     and chosen['full_output_saving_fraction'] >= .10)
    sealed = dict(protocol_sha256=digest(DESIGN), code_sha256=digest(__file__),
        source_audit_sha256=digest(source / 'AUDIT.json'), original_greedy_sha256=digest(BASELINE),
        training_questions=[r['state']['problem_id'] for r in train],
        folds={r['state']['problem_id']: folds[i] for i, r in enumerate(train)},
        chosen=chosen, model=model, training_accuracy_floor=floor, training_gate=training_gate,
        frozen_fixed_mixture=mixture, training_menu=menu, training_fixed=fixed_training,
        original_greedy_training=means(inc))
    write(output / 'FROZEN_CANDIDATE.json', sealed)

    def decision(row):
        return choose(estimates(model, row), chosen['penalty'], chosen['margin'])

    original = archive_metrics(valid, actions, [greedy(r) for r in valid])
    selected = [decision(r) for r in valid]
    dev = archive_metrics(valid, actions, selected)
    valid_result = dict(candidate=means(dev), original_greedy=means(original),
                        paired=economic_contrast(dev, original), actions=dict(Counter(selected)))

    plan, adapters, costs, configs = load_plan(ONLINE_PLAN, digest(ONLINE_PLAN))
    items, rollouts, stored = audit_budget(ONLINE_RAW / f'B{BUDGET}', BUDGET, plan, adapters, costs, configs)
    archived_questions = {r['state']['problem_id'] for r in items}
    assert len(archived_questions) == 48
    assert not archived_questions & {r['state']['problem_id'] for r in rows}
    normalize = lambda r: ' '.join(r['state']['question'].casefold().split())
    assert not {normalize(r) for r in items} & {normalize(r) for r in rows}
    fork_index = {(r['state_id'], r['action']): r for r in rollouts}
    enriched = [{**r, 'features': features(State.from_dict(r['state']))} for r in items]
    choices = [decision(r) for r in enriched]
    candidate = archived_online_records(items, fork_index, choices)
    greedy_choices = {r['state_id']: r['action'] for r in stored if r['group'] == 'original70_greedy'}
    references = {'original70_greedy': archived_online_records(
        items, fork_index, [greedy_choices[r['state_id']] for r in items])}
    for action in ACTIONS:
        references[action] = archived_online_records(items, fork_index, [fixed_action(r, action) for r in items])
    if mixture:
        weighted = []
        row_metrics = tuple(k for k in candidate[0] if k not in ('action', 'problem_id'))
        for i, row in enumerate(candidate):
            metrics = {k: sum(arm['probability'] * references[arm['id']][i][k] for arm in mixture['mix'])
                       for k in row_metrics}
            weighted.append(dict(problem_id=row['problem_id'], **metrics))
        references['training_fixed_mixture'] = weighted
    comparisons = {name: contrast(candidate, values) for name, values in references.items()}
    archived = point(candidate)
    prediction = np.asarray([estimates(model, r)[1][a] for r, a in zip(enriched, choices, strict=True)])
    actual = np.asarray([r['full_generated_tokens'] for r in candidate])
    cf = comparisons['original70_greedy']
    vs_mix = comparisons.get('training_fixed_mixture')
    gate = (training_gate and valid_result['paired']['accuracy_difference'] >= .001 - 1e-12
            and valid_result['paired']['full_output_saving_fraction'] >= .10
            and cf['correct_difference']['mean'] >= .001 - 1e-12
            and cf['full_generated_tokens_saving_fraction']['mean'] >= .10
            and vs_mix is not None and vs_mix['correct_difference']['mean'] >= -1e-12
            and vs_mix['full_generated_tokens_saving_fraction']['mean'] > 0.)
    result = dict(utc=datetime.now(timezone.utc).isoformat(), phase='archived_development_replay',
        frozen_candidate_sha256=digest(output / 'FROZEN_CANDIDATE.json'),
        original_online_protocol_sha256=digest(ONLINE_PLAN), training_questions=len(train),
        reused_v6_development_questions=len(valid), archived_v49_questions=len(archived_questions),
        v6_development=valid_result, v49_candidate=archived,
        v49_controls={name: point(values) for name, values in references.items()},
        v49_contrasts=comparisons, selected_token_wape=float(np.abs(prediction - actual).sum() / actual.sum()),
        v49_actions=dict(Counter(choices)),
        v49_timing_scope='Archived execution components excluding policy evaluation',
        training_gate=training_gate, advancement_gate=gate, incumbent_replaced=False,
        confirmation_used=False, new_model_generations=0)
    write(output / 'SUMMARY.json', result)
    print(dict(penalty=chosen['penalty'], margin=chosen['margin'], training=training_gate,
               advancement=gate, old_dev=valid_result['paired'], v49_accuracy=archived['correct'],
               v49_tokens=archived['full_generated_tokens'], v49_wape=result['selected_token_wape']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
