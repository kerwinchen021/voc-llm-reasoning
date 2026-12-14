"""Describe training-only action-contrast noise under the observed seed coupling.

Same seeds need not reduce variance. The independent reference is the variance
formula for hypothetical independent action samples with the same marginal
variances and repeat counts, not a newly generated unpaired experiment.
Four repeats provide noisy variance estimates; no population guarantee follows.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import audit_collection, digest, require
from voc_controller.pipeline import read_jsonl


def paired_noise(reference, alternative):
    reference, alternative = np.asarray(reference, float), np.asarray(alternative, float)
    require(reference.ndim == alternative.ndim == 1 and reference.shape == alternative.shape,
            'Need equal one-dimensional paired samples')
    require(len(reference) >= 2 and np.isfinite(reference).all() and np.isfinite(alternative).all(),
            'Need at least two finite paired observations')
    n = len(reference)
    covariance = float(np.cov(reference, alternative, ddof=1)[0, 1])
    independent = float((np.var(reference, ddof=1)+np.var(alternative, ddof=1))/n)
    paired = float(np.var(alternative-reference, ddof=1)/n)
    require(math.isclose(paired, independent-2*covariance/n, abs_tol=1e-10),
            'Paired variance identity failed')
    return {'repeats': n, 'mean_action_minus_stop': float(np.mean(alternative-reference)),
            'within_state_sample_covariance': covariance,
            'paired_variance_of_mean_contrast': paired,
            'hypothetical_independent_variance_of_mean_contrast': independent}


def aggregate(rows):
    fields = ('mean_action_minus_stop', 'within_state_sample_covariance',
              'paired_variance_of_mean_contrast',
              'hypothetical_independent_variance_of_mean_contrast')
    result = {'questions': len(rows), 'repeat_counts': sorted({r['repeats'] for r in rows})}
    result.update({key: sum(r[key] for r in rows)/len(rows) for key in fields})
    independent = result['hypothetical_independent_variance_of_mean_contrast']
    result['ratio_of_mean_variances_paired_over_independent'] = (
        result['paired_variance_of_mean_contrast']/independent if independent > 0 else None)
    result['questions_with_lower_empirical_paired_variance'] = sum(
        r['paired_variance_of_mean_contrast'] < r['hypothetical_independent_variance_of_mean_contrast']-1e-12
        for r in rows)
    result['questions_with_higher_empirical_paired_variance'] = sum(
        r['paired_variance_of_mean_contrast'] > r['hypothetical_independent_variance_of_mean_contrast']+1e-12
        for r in rows)
    return result


def analyze(directory, penalty=.1):
    require(math.isfinite(penalty) and penalty >= 0, 'Use a finite nonnegative token penalty')
    directory = Path(directory)
    # Check purpose before opening any outcome file. This command is training-only.
    manifest = json.loads((directory/'manifest.json').read_text())
    require(manifest['purpose'] == 'collect', 'Refuse held-out comparison outcomes')
    manifest, items, outcomes, proof = audit_collection(directory, 'collect')
    require(manifest['status'] == 'complete', 'Need complete training acquisition')
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in outcomes:
        grouped[row['state_id']][row['action']][row['repeat']] = row
    metrics = {
        'correctness': lambda row: float(row['correct']),
        'action_tokens_per_1024': lambda row: row['cost']['generated_tokens']/1024,
        'token_utility': lambda row: float(row['correct'])-penalty*row['cost']['generated_tokens']/1024,
    }
    values = defaultdict(list)
    for item in items:
        pairs = grouped[item['state_id']]
        stop = pairs['STOP']
        require(len(stop) >= 2, 'Insufficient repeats for within-state variance')
        for action in item['eligible']:
            if action == 'STOP':
                continue
            samples = pairs[action]
            require(stop.keys() == samples.keys(), 'Unmatched paired repeats')
            repeats = sorted(stop)
            require(all(stop[r]['seed'] == samples[r]['seed'] for r in repeats), 'Unmatched paired seeds')
            for metric, measure in metrics.items():
                value = paired_noise([measure(stop[r]) for r in repeats],
                                     [measure(samples[r]) for r in repeats])
                values[(item['partition'], action, metric)].append(value)
                values[('all-training-and-calibration', action, metric)].append(value)
    return {'training_only': True, 'test_outcomes_read': False, 'penalty_per_1024_tokens': penalty,
            'questions': len(items), 'rollouts': len(outcomes),
            'groups': [{'partition': partition, 'action_vs_stop': action, 'metric': metric, **aggregate(rows)}
                       for (partition, action, metric), rows in sorted(values.items())],
            'input_sha256': proof['sha256'], 'analysis_source_sha256': digest(__file__),
            'note': __doc__+' Shared prefix cancels in each action contrast. Each eligible question has equal weight; this is not an action-selection or frontier improvement estimate.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--penalty', type=float, default=.1)
    args = parser.parse_args()
    require(not Path(args.output).exists(), 'Preserve previous diagnostics')
    report = analyze(args.input, args.penalty)
    Path(args.output).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'training_only': True, 'questions': report['questions'], 'groups': len(report['groups'])}))


if __name__ == '__main__':
    main()
