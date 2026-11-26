"""Analyze independent, paired counterfactual draws without selecting a policy."""
from collections import defaultdict
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np

from stochastic_voc.data import digest
from stochastic_voc.metrics import scalar_cluster_ci
from voc_controller.pipeline import read_jsonl, write_json


def paired_intervals(values, samples=4000, seed=8503):
    """One state per question; retain action pairing in each repeat resample.

    values is question x repeat x metric. Hierarchical intervals are a finite-R
    sensitivity analysis, not an estimate using independent actions.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 3 or not len(x):
        raise ValueError('Expected nonempty question x repeat x metric array')
    n, r, _ = x.shape
    rng = np.random.default_rng(seed)
    problems = rng.integers(0, n, (samples, n))
    problem_means = x.mean(1)[problems].mean(1)
    repeats = rng.integers(0, r, (samples, n, r))
    hierarchical_means = x[problems[:, :, None], repeats].mean((1, 2))
    return dict(mean=x.mean((0, 1)).tolist(),
                problem_ci95=np.quantile(problem_means, [.025, .975], axis=0).T.tolist(),
                hierarchical_paired_repeat_ci95=np.quantile(hierarchical_means, [.025, .975], axis=0).T.tolist(),
                questions=n, repeats=r, bootstrap_samples=samples,
                metrics=['accuracy_difference', 'generated_token_difference', 'utility_difference'],
                selection_adjusted=False)


def build_state(item, rows, penalty, seconds_weight, repeats):
    allowed = item['eligible']
    by = {(r['action'], r['repeat']): r for r in rows}
    expected = {(a, i) for a in allowed for i in range(repeats)}
    if len(by) != len(rows) or set(by) != expected:
        raise ValueError('Missing or duplicate independent action/repeat pairs')
    for repeat in range(repeats):
        seeds = {by[(a, repeat)]['seed'] for a in allowed}
        if seeds != {item['independent_reference_seeds'][repeat]}:
            raise ValueError('Independent action draws lost paired seeds')
    tensor = np.empty((len(allowed), repeats, 3))
    prefix = len(item['state']['reasoning'])
    for ai, a in enumerate(allowed):
        for repeat in range(repeats):
            row = by[(a, repeat)]
            if not row['cost']['complete'] or row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold'):
                raise ValueError('Incomplete reference outcome')
            c = row['cost']
            cost = c['generated_tokens'] / 1024 + seconds_weight * c['tool_s']
            tensor[ai, repeat] = [float(row['correct']), prefix+c['generated_tokens'], float(row['correct'])-penalty*cost]
    qref = tensor[:, :, 2].mean(1)
    qhat = np.asarray([item['reliability']['predicted_q'][a] for a in allowed])
    greedy = allowed.index(item['choices']['greedy']['action'])
    split_selected, split_values = [], []
    for fit in combinations(range(repeats), repeats//2):
        test = [i for i in range(repeats) if i not in fit]
        best = int(np.argmax(tensor[:, fit, 2].mean(1)))
        split_selected.append(allowed[best])
        split_values.append(float(tensor[best, test, 2].mean()))
    return dict(state_id=item['state_id'], problem_id=item['state']['problem_id'],
                dataset='math500' if item['state']['problem_id'].startswith('math500:') else 'gsm8k',
                reliability=item['reliability'], allowed=allowed, tensor=tensor,
                q_reference=qref.tolist(), predicted_q=qhat.tolist(),
                selected_value_bias=float(qhat[greedy]-qref[greedy]),
                empirical_best_action=allowed[int(np.argmax(qref))],
                greedy_rank_error=float(qref[greedy] < max(qref)-1e-12),
                split_reference_selected_actions=split_selected,
                split_reference_best_action_eval_mean=float(np.mean(split_values)),
                split_reference_top_action_stability=max(split_selected.count(a) for a in allowed)/len(split_selected),
                choices=item['choices'])


def summarize(reference_dir, checkpoint):
    root = Path(reference_dir)
    manifest = json.loads((root/'manifest.json').read_text())
    if manifest['status'] != 'complete' or manifest['errors']:
        raise ValueError('Only complete independent reference data may be summarized')
    if digest(checkpoint) != manifest['checkpoint_sha256']:
        raise ValueError('Reference checkpoint hash mismatch')
    model = json.loads(Path(checkpoint).read_text())
    if model['seconds_weight'] != 0:
        raise ValueError('Nonzero seconds weight needs explicit per-policy controller cost')
    groups = defaultdict(list)
    for row in read_jsonl(root/'rollouts.jsonl'):
        groups[row['state_id']].append(row)
    items = read_jsonl(root/'states.jsonl')
    plan = manifest['plan']
    if {i['state']['problem_id'] for i in items} != set(plan['selected_problem_ids']):
        raise ValueError('Preselected reference cohort changed')
    if len(items) != len(plan['selected_problem_ids']) or set(groups) != {i['state_id'] for i in items}:
        raise ValueError('Reference must have exactly one state per preselected question')
    states = [build_state(i, groups[i['state_id']], model['penalty'], model['seconds_weight'], plan['repeats']) for i in items]
    subsets = {'all': states}
    for dataset in sorted({s['dataset'] for s in states}):
        subsets['dataset:'+dataset] = [s for s in states if s['dataset']==dataset]
    for name, cut in plan['subgroup_thresholds'].items():
        for low in [True, False]:
            subsets[name+(':low' if low else ':high')] = [s for s in states
                if not s['reliability']['singleton'] and (s['reliability'][name]<=cut)==low]
    for action in sorted({s['reliability']['greedy_action'] for s in states}):
        subsets['greedy_action:'+action] = [s for s in states if s['reliability']['greedy_action']==action]
    singleton = [s for s in states if s['reliability']['singleton']]
    if singleton:
        subsets['singleton'] = singleton
    policies = list(states[0]['choices'])
    result = dict(stage='P2_independent_counterfactual_analysis', score_ready=True,
                  manifest_sha256=digest(root/'manifest.json'), checkpoint_sha256=digest(checkpoint),
                  plan_sha256=manifest['plan_sha256'], subgroups={},
                  utility='correct - original_penalty * incremental_generated_tokens / 1024',
                  acquisition={k:manifest[k] for k in ('generated_tokens','inference_calls','inference_s','tool_s','acquisition_wall_s','action_rollouts')},
                  interpretation=[
                      'Policy probabilities and subgroup thresholds were frozen before reference outcomes.',
                      'Expected-policy values integrate frozen action probabilities against four independent action outcomes; they are not additional online runs.',
                      'Reported chosen-action values use the previously committed online choice, not a reference-selected action.',
                      'Empirical maximum regret is upward biased by a finite reference sample; split-reference best-action values use disjoint repeats.',
                      'Bootstrap-head dispersion is an uncalibrated reliability proxy, not a posterior uncertainty estimate.',
                      'Pointwise exploratory intervals; no multiple-comparison or policy-selection adjustment.',
                      'Single checkpoint and one budget cannot identify sequential distribution shift or T(D,B) scaling.',
                      'Reference prefix is shared with online evaluation; continuation seeds are independent.'])
    for label, subset in subsets.items():
        if not subset:
            result['subgroups'][label] = dict(questions=0, policies={})
            continue
        out = dict(questions=len(subset), policies={},
                   selected_value_bias=scalar_cluster_ci([s['selected_value_bias'] for s in subset]),
                   empirical_greedy_rank_error=scalar_cluster_ci([s['greedy_rank_error'] for s in subset]),
                   split_reference_top_action_stability=scalar_cluster_ci([s['split_reference_top_action_stability'] for s in subset]))
        for name in policies:
            delta, chosen, regrets, biases, scores = [], [], [], [], []
            for s in subset:
                a, y = s['allowed'], s['tensor']
                p = np.asarray([s['choices'][name]['probabilities'][k] for k in a])
                pg = np.asarray([s['choices']['greedy']['probabilities'][k] for k in a])
                if not np.isclose(p.sum(), 1) or np.any(p<0):
                    raise ValueError('Invalid saved policy probabilities')
                value = np.einsum('a,arm->rm', p, y)
                base = np.einsum('a,arm->rm', pg, y)
                scores.append(value.mean(0))
                delta.append(value-base)
                chosen.append(y[a.index(s['choices'][name]['action'])]-y[a.index(s['choices']['greedy']['action'])])
                regrets.append(max(s['q_reference'])-float(value[:,2].mean()))
                biases.append(float(p@(np.asarray(s['predicted_q'])-np.asarray(s['q_reference']))))
            out['policies'][name] = dict(
                expected_accuracy=float(np.mean(scores, axis=0)[0]),
                expected_full_generated_tokens=float(np.mean(scores, axis=0)[1]),
                expected_utility=float(np.mean(scores, axis=0)[2]),
                expected_paired_vs_greedy=paired_intervals(delta),
                committed_choice_paired_vs_greedy=paired_intervals(chosen),
                empirical_max_regret=scalar_cluster_ci(regrets),
                policy_weighted_prediction_bias=scalar_cluster_ci(biases))
        result['subgroups'][label] = out
    write_json(root/'summary.json', result)
    with (root/'diagnostic_states.jsonl').open('w') as handle:
        for state in states:
            handle.write(json.dumps({k:v for k,v in state.items() if k not in ('tensor','choices')},allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference',required=True)
    parser.add_argument('--checkpoint',required=True)
    args=parser.parse_args()
    result=summarize(args.reference,args.checkpoint)
    print(json.dumps({'score_ready':result['score_ready'],'questions':result['subgroups']['all']['questions']}))
