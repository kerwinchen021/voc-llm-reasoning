"""Describe frozen predictions against noisy test outcomes, without choosing again.

Post-hoc diagnosis only. The same two rollouts select and score the sampled
oracle, so its value is optimistic; empirical interval coverage is not a
population calibration guarantee. No model is trained by this command.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from voc_controller.pipeline import read_jsonl, utility
from voc_controller.seal import load_choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', required=True)
    parser.add_argument('--secondary', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    directory = Path(args.primary)
    manifest = json.loads((directory/'manifest.json').read_text())
    states = read_jsonl(directory/'states.jsonl')
    outcomes = defaultdict(list)
    for row in read_jsonl(directory/'rollouts.jsonl'):
        outcomes[(row['state_id'], row['action'])].append(row)
    metadata, choices = load_choices(directory, args.secondary)
    models = {name: row['penalty'] for name, row in manifest['frozen_models'].items()}
    models[metadata['name']] = metadata['penalty']
    reports = {}
    for name, penalty in models.items():
        squared, covered, regret, rank, counts = [], [], [], [], Counter()
        for item in states:
            saved = choices[item['state_id']] if name == metadata['name'] else item['policies'][name]
            action, predictions = saved['action'], saved['predictions']
            counts[action] += 1
            q = {a: sum(utility(r, penalty) for r in outcomes[(item['state_id'], a)]) /
                    len(outcomes[(item['state_id'], a)]) for a in item['eligible']}
            regret.append(max(q.values())-q[action])
            for a, prediction in predictions.items():
                squared.append((prediction['mean']-q[a])**2)
                covered.append(prediction['lower'] <= q[a] <= prediction['upper'])
            for a, b in combinations(predictions, 2):
                target = q[a]-q[b]
                estimate = predictions[a]['mean']-predictions[b]['mean']
                if abs(target) > 1e-12:
                    rank.append(.5 if abs(estimate) <= 1e-12 else float(target*estimate > 0))
        reports[name] = {'penalty': penalty, 'action_counts': dict(counts),
                         'value_rmse_vs_two_repeat_targets': (sum(squared)/len(squared))**.5,
                         'empirical_prediction_interval_coverage': sum(covered)/len(covered),
                         'mean_optimistic_sampled_oracle_regret': sum(regret)/len(regret),
                         'within_prefix_pair_order_accuracy': sum(rank)/len(rank),
                         'non_tied_target_pairs': len(rank)}
    changed = [{'problem_id': r['state']['problem_id'],
                'old_action': r['policies']['VoC_lambda_0.1']['action'],
                'new_action': choices[r['state_id']]['action']}
               for r in states if r['policies']['VoC_lambda_0.1']['action'] != choices[r['state_id']]['action']]
    report = {'stage': 'Post-hoc diagnosis; original frozen scoring and saved predictions',
              'note': __doc__, 'models': reports, 'training_investment_changed_choices': changed}
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
