"""Post-hoc scoring sensitivity; never changes frozen labels or controller choices.

Accept a leading currency symbol and a complete, true arithmetic equality in an
explicit answer. Do not strip units, select numbers from prose or convert units.
The original numeric grader and primary study remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re

from voc_baseline.grading import Grade, extract_answer, grade_answer, numeric_value
from voc_controller.pipeline import read_jsonl
from voc_controller.seal import load_choices
from voc_controller.state import arithmetic
from voc_controller.tradeoff import _fixed, _replay, _summary, paired_comparison


def surface_grade(text, gold):
    prediction = extract_answer(text)
    if prediction is None:
        return Grade(False, 'invalid_answer', None)
    candidate = re.sub(r'^(?:\\?[$£€])\s*', '', prediction.strip())
    try:
        if candidate.count('=') == 1:
            left, right = candidate.split('=')
            value = numeric_value(right)
            if arithmetic(left) != value:
                raise ValueError('False final equality')
        else:
            value = numeric_value(candidate)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return Grade(False, 'invalid_answer', prediction)
    return Grade(value == numeric_value(gold), 'ok', prediction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', required=True)
    parser.add_argument('--secondary', required=True)
    parser.add_argument('--gold-parquet', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    # Optional analysis-only dependency; never downloaded/installed by this CLI.
    import pyarrow.parquet as pq
    directory = Path(args.primary)
    metadata = json.loads((directory/'manifest.json').read_text())
    if (metadata['purpose'] != 'compare' or metadata['status'] != 'complete' or
            metadata['fixture_only'] or metadata['dataset']['source'] != 'openai/gsm8k' or
            metadata['dataset']['split'] != 'test'):
        raise ValueError('Need a complete real GSM8K test comparison')
    secondary, choices = load_choices(directory, args.secondary)
    states = read_jsonl(directory/'states.jsonl')
    raw = read_jsonl(directory/'rollouts.jsonl')
    dataset = pq.read_table(args.gold_parquet).to_pylist()
    gold = {}
    for item in states:
        state = item['state']
        source = dataset[int(state['problem_id'].rsplit(':', 1)[1])]
        if source['question'] != state['question']:
            raise ValueError('Gold snapshot question mismatch')
        gold[state['problem_id']] = source['answer'].rsplit('####', 1)[1].strip()
    outcomes, changes = defaultdict(list), []
    for row in raw:
        target = gold[row['problem_id']]
        original = grade_answer(row['answer']['text'], target, 'numeric')
        if asdict(original) != {k: row[k] for k in ('correct', 'status', 'prediction')}:
            raise ValueError('Original grading does not reproduce')
        revised = surface_grade(row['answer']['text'], target)
        if revised != original:
            changes.append({'problem_id': row['problem_id'], 'action': row['action'],
                            'repeat': row['repeat'], 'gold': target,
                            'original': asdict(original), 'surface_audit': asdict(revised)})
        outcomes[(row['state_id'], row['action'])].append({**row, **asdict(revised)})
    policies = _fixed(states, outcomes)
    for name in metadata['frozen_models']:
        policies[name] = _replay(states, outcomes, lambda item, n=name:
                                 (item['policies'][n]['action'], item['policies'][n]['controller_s']))
    policies[secondary['name']] = _replay(states, outcomes, lambda item:
        (choices[item['state_id']]['action'], choices[item['state_id']]['controller_s']))
    for rows in policies.values():
        for state, row in zip(states, rows):
            row['full_solver_s'] += state['eligibility_s'] + row['controller_s_cpu']
    # Recompute the same-budget fixed-mixture comparison for this sensitivity
    # too; a lower-cost policy must not be judged only against Continue.
    import numpy as np
    from scripts.plot_comparison import fixed_mixture_envelope, interval
    rng = random.Random(42)
    indices = np.asarray([rng.choices(range(len(states)), k=len(states)) for _ in range(20000)])
    metrics = {}
    for name, rows in policies.items():
        metrics[name] = {}
        for metric in ('accuracy', 'full_generated_tokens'):
            values = np.asarray([row[metric] for row in rows])
            metrics[name][metric] = (values.mean(), values[indices].mean(axis=1))
    fixed = [name for name in policies if not name.startswith('VoC_')]
    gaps = {}
    for name in policies:
        if name in fixed:
            continue
        sampled = fixed_mixture_envelope(
            np.asarray([metrics[a]['full_generated_tokens'][1] for a in fixed]),
            np.asarray([metrics[a]['accuracy'][1] for a in fixed]), metrics[name]['full_generated_tokens'][1])
        empirical = fixed_mixture_envelope(
            np.asarray([[metrics[a]['full_generated_tokens'][0]] for a in fixed]),
            np.asarray([[metrics[a]['accuracy'][0]] for a in fixed]),
            np.asarray([metrics[name]['full_generated_tokens'][0]]))[0]
        feasible = np.isfinite(sampled)
        gaps[name] = {'mean_accuracy_gap': float(metrics[name]['accuracy'][0]-empirical)
                      if np.isfinite(empirical) else None,
                      'bootstrap_95': interval(metrics[name]['accuracy'][1]-sampled) if feasible.all() else None,
                      'feasible_resample_fraction': float(feasible.mean())}
    output = {'stage': 'Post-hoc scoring sensitivity, after unblinding; not the primary endpoint',
              'definition': __doc__, 'questions': len(states), 'rollouts': len(raw),
              'gold_source': 'https://huggingface.co/datasets/openai/gsm8k/tree/' +
                             metadata['dataset']['resolved_revision'] + '/main',
              'gold_parquet_sha256': hashlib.sha256(Path(args.gold_parquet).read_bytes()).hexdigest(),
              'original_grades_reproduced': True, 'changed_rows': changes,
              'unchanged_controller_choices': True,
              'budget_matched_gap_vs_fixed_mixtures': gaps,
              'bootstrap': {'unit': 'question', 'samples': 20000, 'seed': 42,
                            'note': 'Post-hoc, pointwise exploratory intervals, not simultaneous confidence.'},
              'policy_points': [_summary(name, rows) for name, rows in policies.items()],
              'paired_vs_continue': {name: paired_comparison(rows, policies['CONTINUE_ELSE_STOP'], samples=20000)
                                     for name, rows in policies.items() if name != 'CONTINUE_ELSE_STOP'},
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    Path(args.output).write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'changed_rows': changes,
                      'accuracy': {p['name']: p['accuracy'] for p in output['policy_points']}}, indent=2))


if __name__ == '__main__':
    main()
