"""Offline development diagnostics, never an independent policy evaluation.

Replay selects actions using saved causal states, then reads their paired outcomes.
The sampled oracle deliberately reads outcomes and is an optimistic diagnostic.
Generated tokens are a cost proxy; raw tool, prefill and timing costs stay separate.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

from .model import fit
from .pipeline import new_output, read_jsonl, targets, utility, write_json
from .state import State


def _nonnegative(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')


def break_even(upfront, baseline_per_query, policy_per_query):
    """Arithmetic scenario in ONE shared unit; does not establish equal quality."""
    for name, value in [('upfront', upfront), ('baseline', baseline_per_query),
                        ('policy', policy_per_query)]:
        _nonnegative(value, name)
    saving = baseline_per_query - policy_per_query
    return math.ceil(upfront / saving) if saving > 0 else None


def pareto(points):
    """Nondominated accuracy/cost points; identical points may share a location."""
    return sorted([p for p in points if not any(
        q['mean_full_generated_tokens'] <= p['mean_full_generated_tokens'] and
        q['accuracy'] >= p['accuracy'] and
        (q['mean_full_generated_tokens'] < p['mean_full_generated_tokens'] or
         q['accuracy'] > p['accuracy']) for q in points)],
        key=lambda p: (p['mean_full_generated_tokens'], p['name']))


def randomized_frontier(points):
    """Upper concave envelope attainable by input-independent policy mixtures."""
    hull = []
    for point in pareto(points):
        if hull and point['mean_full_generated_tokens'] == hull[-1]['mean_full_generated_tokens']:
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            slope_left = ((b['accuracy'] - a['accuracy']) *
                          (point['mean_full_generated_tokens'] - b['mean_full_generated_tokens']))
            slope_right = ((point['accuracy'] - b['accuracy']) *
                           (b['mean_full_generated_tokens'] - a['mean_full_generated_tokens']))
            if slope_left > slope_right:
                break
            hull.pop()
        hull.append(point)
    return hull


def mixture_accuracy(points, budget):
    """Expected accuracy of the best fixed-policy mixture within token budget."""
    hull = randomized_frontier(points)
    if not hull or budget < hull[0]['mean_full_generated_tokens']:
        return None
    for a, b in zip(hull, hull[1:]):
        if budget <= b['mean_full_generated_tokens']:
            fraction = ((budget - a['mean_full_generated_tokens']) /
                        (b['mean_full_generated_tokens'] - a['mean_full_generated_tokens']))
            return a['accuracy'] + fraction * (b['accuracy'] - a['accuracy'])
    return hull[-1]['accuracy']


def _interval(values):
    ordered = sorted(values)
    def percentile(p):
        index = (len(ordered) - 1) * p
        lower = math.floor(index)
        return ordered[lower] + (ordered[math.ceil(index)] - ordered[lower]) * (index - lower)
    degenerate = ordered[0] == ordered[-1]
    return {'low': percentile(.025), 'high': percentile(.975),
            'degenerate': degenerate,
            'note': 'Zero-width empirical resampling is not certainty about the population.'
            if degenerate else 'Exploratory paired question-bootstrap percentile interval.'}


def paired_comparison(candidate, reference, *, samples=5000, seed=42):
    """Each row is ONE question mean, not an independent rollout repeat."""
    if type(samples) is not int or samples <= 0:
        raise ValueError('bootstrap samples must be positive')
    left = {r['question_key']: r for r in candidate}
    right = {r['question_key']: r for r in reference}
    if not left or len(left) != len(candidate) or len(right) != len(reference) or left.keys() != right.keys():
        raise ValueError('Comparisons require the same unique questions')
    metrics = ('accuracy', 'full_generated_tokens', 'full_solver_s')
    differences = {m: [left[q][m] - right[q][m] for q in sorted(left)] for m in metrics}
    rng = random.Random(seed)
    draws = {m: [] for m in metrics}
    for _ in range(samples):
        indices = rng.choices(range(len(left)), k=len(left))
        for metric in metrics:
            draws[metric].append(sum(differences[metric][i] for i in indices) / len(indices))
    return {m: {'mean_difference': sum(differences[m])/len(left),
                'bootstrap_95': _interval(draws[m])} for m in metrics}


def _summary(name, rows):
    n = len(rows)
    metrics = ('accuracy', 'full_generated_tokens', 'full_input_tokens_submitted',
               'full_solver_s', 'tool_calls', 'tool_s', 'controller_s_cpu')
    result = {'name': name, 'questions': n}
    for metric in metrics:
        result[metric if metric == 'accuracy' else 'mean_' + metric] = sum(r[metric] for r in rows) / n
    result['action_counts_questions'] = {a: sum(r['action'] == a for r in rows)
                                        for a in sorted({r['action'] for r in rows})}
    return result


def _replay(items, outcomes, choose):
    rows = []
    for item in items:
        state = item['state']
        decision = choose(item)
        action, controller_s = decision[:2]
        overhead = decision[2] if len(decision) == 3 else {}
        if action not in item['eligible']:
            raise ValueError('Policy selected ineligible action')
        samples = outcomes[(item['state_id'], action)]
        n = len(samples)
        def mean(field):
            return sum(r['cost'][field] for r in samples) / n
        rows.append({'question_key': ' '.join(state['question'].split()),
                     'state_id': item['state_id'], 'action': action,
                     'accuracy': sum(r['correct'] for r in samples) / n,
                     'full_generated_tokens': len(state['reasoning']) + mean('generated_tokens') + overhead.get('generated_tokens', 0),
                     'full_input_tokens_submitted': len(state['prompt']) + mean('input_tokens_submitted') + overhead.get('input_tokens_submitted', 0),
                     'full_solver_s': state['prefix_wall_s'] + mean('solver_s'),
                     'tool_calls': mean('tool_calls'), 'tool_s': mean('tool_s'),
                     'controller_s_cpu': controller_s})
    return rows


def _fixed(items, outcomes):
    result = {}
    for action in ('STOP', 'CONTINUE', 'VERIFY', 'RESTART'):
        name = action if action == 'STOP' else action + '_ELSE_STOP'
        result[name] = _replay(items, outcomes,
                              lambda item, a=action: (a if a in item['eligible'] else 'STOP', 0.))
    return result


def analyze(directory, output, *, penalties=(0., .05, .1, .2, .4, .8),
            bootstrap_samples=5000, seed=42, fit_controllers=False, epochs=300, ensemble=5,
            deployment_queries=(100, 1000, 10000)):
    if (not penalties or len(set(penalties)) != len(penalties) or
            type(bootstrap_samples) is not int or bootstrap_samples <= 0):
        raise ValueError('Use unique penalties and positive bootstrap samples')
    for penalty in penalties:
        _nonnegative(penalty, 'penalty')
    if type(epochs) is not int or epochs <= 0 or type(ensemble) is not int or ensemble < 2:
        raise ValueError('epochs must be positive and ensemble >= 2')
    if not deployment_queries or any(type(n) is not int or n <= 0 for n in deployment_queries):
        raise ValueError('deployment queries must be positive integers')
    directory = Path(directory)
    # Reuse strict provenance, repeat, cost and paired-seed validation.
    items, manifest = targets(directory, 0., 0.)
    keys = [' '.join(r['state']['question'].split()) for r in items]
    if len(set(keys)) != len(keys):
        raise ValueError('Analyze one saved state per question; stratify checkpoints/budgets first')
    if len({r['state']['remaining'] for r in items}) != 1:
        raise ValueError('Analyze one remaining-budget cohort at a time')
    outcomes = {}
    raw = read_jsonl(directory/'rollouts.jsonl')
    for row in raw:
        for field in ('input_tokens_submitted', 'solver_s', 'tool_calls'):
            _nonnegative(row['cost'][field], field)
        outcomes.setdefault((row['state_id'], row['action']), []).append(row)
    for item in items:
        _nonnegative(item['state']['prefix_wall_s'], 'prefix_wall_s')
    fixed = _fixed(items, outcomes)
    points = [_summary(name, rows) for name, rows in fixed.items()]
    hull = randomized_frontier(points)
    total_tokens = sum(len(r['state']['reasoning']) for r in items) + sum(r['cost']['generated_tokens'] for r in raw)
    report = {'schema_version': 1, 'independent_test': False,
              'scope': 'Development action replay; learned results reuse calibration outcomes, not independent evaluation.',
              'fixture_only': manifest['fixture_only'], 'questions': len(items),
              'analysis_settings': {'penalties': sorted(penalties), 'fit_controllers': fit_controllers,
                                    'epochs': epochs, 'ensemble': ensemble, 'seed': seed,
                                    'deployment_queries': list(deployment_queries)},
              'analysis_source_sha256': {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                                         for name in ('tradeoff.py', 'model.py', 'pipeline.py', 'state.py')},
              'input_sha256': {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                               for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')},
              'cost_definition': {'primary_proxy': 'Full generated tokens, including shared checkpoint once per question.',
                                  'penalty_unit': 'Accuracy reward per 1024 generated tokens; tool seconds weight is zero.',
                                  'raw_costs': 'Input tokens, measured solver seconds, tool calls and tool seconds reported separately.',
                                  'controller_overhead': 'CPU dispatch timing is separate; not interchangeable with GPU deployment latency.',
                                  'exclusions': 'Model loading, failed prior runs, downloads, idle provisioning, storage, dollar billing and routing eligibility overhead.'},
              'offline_label_collection': {'generated_tokens': total_tokens,
                                          'wall_s': manifest.get('collection_wall_s'),
                                          'complete_training_dollar_cost': None},
              'fixed_policies': points,
              'pareto_names': [p['name'] for p in pareto(points)],
              'randomized_frontier_names': [p['name'] for p in hull],
              'adjacent_frontier_switch_penalties': [
                  {'lower_cost_policy': a['name'], 'higher_accuracy_policy': b['name'],
                   'penalty_per_1024_tokens': (b['accuracy']-a['accuracy'])*1024 /
                   (b['mean_full_generated_tokens']-a['mean_full_generated_tokens'])}
                  for a, b in zip(hull, hull[1:])],
              'paired_vs_stop': {name: paired_comparison(rows, fixed['STOP'], samples=bootstrap_samples, seed=seed)
                                 for name, rows in fixed.items() if name != 'STOP'},
              'bootstrap': {'unit': 'question, after averaging paired rollout repeats',
                            'samples': bootstrap_samples, 'seed': seed,
                            'note': 'Exploratory development intervals; no simultaneous or adaptive-selection guarantee.'},
              'fixed_penalty_sweep': [], 'learned_calibration_diagnostics': []}
    destination = new_output(output)
    for penalty in sorted(penalties):
        winner = max(points, key=lambda p: p['accuracy'] - penalty*p['mean_full_generated_tokens']/1024)
        # The oracle uses action outcome means from exactly the rows it scores.
        oracle = _replay(items, outcomes, lambda item: (
            max(item['eligible'], key=lambda a: sum(utility(r, penalty) for r in outcomes[(item['state_id'], a)]) /
                len(outcomes[(item['state_id'], a)])), 0.))
        report['fixed_penalty_sweep'].append({'penalty': penalty, 'best_fixed_policy': winner['name'],
                                              'sampled_oracle_optimistic': _summary('SAMPLED_ORACLE', oracle)})
        if not fit_controllers:
            continue
        # Cost-dependent uncertainties must be recomputed, not copied from lambda=0.
        fitted_items, _ = targets(directory, penalty, 0.)
        start = time.perf_counter()
        model, training = fit(fitted_items, penalty=penalty, fixture_only=manifest['fixture_only'],
                              epochs=epochs, ensemble=ensemble, seed=seed)
        fit_s = time.perf_counter()-start
        model.artifact['collection_manifest'] = manifest
        model.artifact['input_sha256'] = report['input_sha256']
        write_json(destination/f'model-penalty-{penalty:g}.json', model.artifact)
        valid = [r for r in items if r['partition'] == 'validation']
        references = _fixed(valid, outcomes)
        reference_points = [_summary(name, rows) for name, rows in references.items()]
        entry = {'penalty': penalty, 'cpu_fit_s': fit_s, 'training': training,
                 'fixed_policies_same_questions': reference_points, 'policies': []}
        for conservative in (True, False):
            def choose(item):
                state = State.from_dict(item['state'])
                start = time.perf_counter()
                action, _ = model.choose(state, item['eligible'], conservative=conservative)
                return action, time.perf_counter()-start
            rows = _replay(valid, outcomes, choose)
            point = _summary('VoC_CONSERVATIVE' if conservative else 'VoC_GREEDY', rows)
            expected = mixture_accuracy(reference_points, point['mean_full_generated_tokens'])
            point['gap_vs_fixed_randomized_frontier'] = point['accuracy']-expected if expected is not None else None
            reference = _summary('CONTINUE_ELSE_STOP', references['CONTINUE_ELSE_STOP'])
            quality_met = point['accuracy'] >= reference['accuracy']
            point['token_amortization_scenario'] = {
                'upfront_label_tokens': total_tokens,
                'deployment_counts': [{'queries': n, 'generated_tokens_per_query_including_labels':
                                       point['mean_full_generated_tokens'] + total_tokens/n}
                                      for n in deployment_queries],
                'continue_accuracy_met_on_calibration_only': quality_met,
                'arithmetic_break_even_queries_vs_continue': break_even(
                    total_tokens, reference['mean_full_generated_tokens'], point['mean_full_generated_tokens'])
                    if quality_met else None,
                'note': 'Token scenario only; calibration quality is not independently established. CPU fitting and other study costs remain separate.'}
            entry['policies'].append(point)
        report['learned_calibration_diagnostics'].append(entry)
    write_json(destination/'report.json', report)
    with (destination/'fixed_policies.csv').open('w', newline='') as handle:
        columns = [k for k in points[0] if k != 'action_counts_questions']
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(points)
    return report
