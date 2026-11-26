"""Fresh, frozen, paired one-decision evaluation using the original action executor.

Every policy commits its action before any action outcome is generated. Identical
choices share the fresh action result, as in voc_controller.compare. All feasible
forks are measured; their acquisition cost is never called deployment cost.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from voc_baseline.inference import derived_seed
from voc_controller.actions import execute
from voc_controller.evaluate import preflight
from voc_controller.pipeline import grade, initialize, read_jsonl, write_json
from voc_controller.state import checkpoint, eligible
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.data import digest
from stochastic_voc.metrics import paired_cluster_ci, pareto_relation, summarize_records
from stochastic_voc.policies import make_policy


def utc():
    return datetime.now(timezone.utc).isoformat()


def append(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + '\n')
    handle.flush()


def commit_choices(adapter, state, allowed, candidates, seed):
    """No answers or rollouts are arguments to action selection."""
    choices = {}
    for candidate in candidates:
        name, spec = candidate['id'], candidate['config']
        before = time.perf_counter()
        if spec['kind'] == 'legacy_conservative':
            action, predictions = adapter.model.choose(state, allowed, conservative=True)
            decision = dict(action=action, probabilities={a: float(a == action) for a in allowed},
                            q_values={a: predictions[a]['mean'] for a in allowed}, entropy=0.,
                            temperature=None, rng_state_id=None, policy='legacy_conservative',
                            diagnostics={'rule': 'unchanged original conservative chooser'})
        else:
            rng = random.Random(derived_seed(seed, state.problem_id, 'action_sampling'))
            selected, predictions, _, old_greedy = adapter.select(make_policy(spec), state, allowed, rng)
            decision = selected.to_dict()
            if name == 'greedy' and decision['action'] != old_greedy:
                raise AssertionError('Original greedy compatibility failed')
        choices[name] = {**decision, 'controller_s': time.perf_counter() - before,
                         'predictions': predictions}
    return choices


def deployment_record(choice, outcome, state, seed, eligibility_s, dataset):
    cost = outcome['cost']
    return {**choice, 'problem_id': state.problem_id, 'state_id': state.id,
            'dataset': dataset, 'policy_seed': seed, 'prefix_seed': seed,
            'llm_action_seed': outcome['seed'], 'correct': outcome['correct'],
            'status': outcome['status'], 'cost_complete': cost['complete'],
            'full_generated_tokens': len(state.reasoning) + cost['generated_tokens'],
            'incremental_generated_tokens': cost['generated_tokens'],
            'input_tokens_submitted': len(state.prompt) + cost['input_tokens_submitted'],
            'inference_calls': 1 + cost['inference_calls'], 'tool_calls': cost['tool_calls'],
            'tool_s': cost['tool_s'], 'eligibility_s': eligibility_s,
            'full_inference_s': state.prefix_s + cost['inference_s'],
            'fresh_latency_component_sum_s': state.prefix_wall_s + cost['solver_s'] +
                eligibility_s + choice['controller_s'],
            'controller_decisions': 1, 'budget_violation': cost['generated_tokens'] > state.remaining,
            'evaluation_kind': 'fresh_paired_online_single_decision',
            'shared_action_outcome_across_policies': True,
            'fresh_prefix_and_continuation_for_each_seed': True}


def summarize(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    rows = read_jsonl(directory / 'records.jsonl')
    states = read_jsonl(directory / 'states.jsonl')
    forks = read_jsonl(directory / 'rollouts.jsonl')
    errors = read_jsonl(directory / 'errors.jsonl')
    expected = len(manifest['dataset']['ids']) * len(manifest['run_config']['seeds'])
    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row['configuration']].append(row)
    candidates = [r['id'] for r in manifest['frozen_candidates']]
    ready = (manifest['status'] == 'complete' and not errors and len(states) == expected
             and set(by_policy) == set(candidates)
             and all(len(by_policy[name]) == expected for name in candidates)
             and all(r['cost_complete'] and not r['budget_violation'] for r in rows))
    expected_pairs = {(pid, seed) for pid in manifest['dataset']['ids']
                      for seed in manifest['run_config']['seeds']}
    for name, values in by_policy.items():
        pairs = [(r['problem_id'], r['policy_seed']) for r in values]
        if len(set(pairs)) != len(pairs) or (ready and set(pairs) != expected_pairs):
            raise ValueError('Duplicate or missing problem-seed pairs')
    report = {'scope': 'Fresh LLM generations; frozen single-decision policies commit before outcomes',
              'score_ready_for_reporting': ready, 'planned_episodes_per_policy': expected,
              'completed_states': len(states), 'errors': errors, 'policies': {},
              'selection_sha256': manifest['selection_sha256'],
              'checkpoint_sha256': manifest['checkpoint_sha256'],
              'acquisition': {
                  'generated_tokens_measured': sum(len(s['state']['reasoning']) for s in states) +
                      sum(r['cost']['generated_tokens'] for r in forks),
                  'inference_calls_measured': len(states) + sum(r['cost']['inference_calls'] for r in forks),
                  'measured_inference_s': sum(s['state']['prefix_s'] for s in states) +
                      sum(r['cost']['inference_s'] for r in forks),
                  'wall_s': manifest.get('acquisition_wall_s'),
                  'cost_complete': ready, 'action_forks': len(forks)},
              'limitations': [
                  'Small pilot; no claim of detecting a 0.1 percentage-point change.',
                  'Three fresh seed runs per question are clustered, not three independent questions.',
                  'Paired problem bootstrap is conditional on this seed panel and is not selection-adjusted.',
                  'All policies share a prefix and same-action outcomes; fork acquisition cost is separate.',
                  'Latency is the sum of freshly measured prefix, action and controller components; not an independently timed service request.',
                  'One intervention followed by forced finalization; sequential distribution shift is not identifiable.',
                  'One compatible budget; no new budget levels or scaling law inferred.',
                  'All final outcomes are held out from fitting and temperature selection; prior project exposure is not excluded.']}
    def policy_points(grouped):
        points = {}
        baseline = grouped['greedy']
        bp = summarize_records(baseline)
        for name, values in grouped.items():
            point = summarize_records(values)
            point['paired_vs_greedy'] = paired_cluster_ci(values, baseline)
            point['pareto_vs_greedy'] = pareto_relation(point['accuracy'], point['mean_generated_tokens'],
                                                       bp['accuracy'], bp['mean_generated_tokens'])
            point['token_saving_fraction_vs_greedy'] = 1 - point['mean_generated_tokens'] / bp['mean_generated_tokens']
            for metric in ('fresh_latency_component_sum_s', 'input_tokens_submitted', 'inference_calls',
                           'tool_calls', 'tool_s', 'full_inference_s', 'eligibility_s'):
                point['mean_' + metric] = float(np.mean([v[metric] for v in values]))
            points[name] = point
        return points
    if ready:
        report['policies'] = policy_points(by_policy)
        report['by_dataset'] = {
            dataset: policy_points({name: [v for v in values if v['dataset'] == dataset]
                                    for name, values in by_policy.items()})
            for dataset in sorted({r['dataset'] for r in rows})}
    write_json(directory / 'summary.json', report)
    return report


def run(config_path, selection_path, output, *, selection_sha256, deadline_epoch=None, reference_plan=None):
    if digest(selection_path) != selection_sha256:
        raise ValueError('Frozen selection SHA256 mismatch')
    selection = json.loads(Path(selection_path).read_text())
    if selection['test_outcomes_used']:
        raise ValueError('Selection used test labels')
    adapter = FrozenQAdapter(selection['checkpoint'], expected_sha256=selection['checkpoint_sha256'])
    candidates = selection['selected']

    def check(config, spec, problems):
        preflight(adapter.model, config, spec, problems)
        if config.purpose != 'evaluation' or config.backend == 'fixture':
            raise ValueError('Real evaluation configuration required')
        if config.seeds != selection['screening_seeds']:
            raise ValueError('Seed panel must match the previously frozen three-seed screen')
        if spec['repeats'] != 1:
            raise ValueError('This pilot generates one action outcome per fresh prefix-seed')

    config, spec, problems, backend, destination, manifest = initialize(config_path, output, 'stochastic_online', preflight=check)
    start = time.perf_counter()
    source = adapter.artifact['collection_manifest']['model']
    manifest.update(created_utc=utc(), selection_sha256=selection_sha256,
                    checkpoint_sha256=adapter.sha256, no_retraining=True,
                    frozen_candidates=candidates, selection=selection,
                    source_files_sha256={str(p): digest(p) for package in ('stochastic_voc', 'voc_controller', 'voc_baseline')
                                         for p in sorted(Path(package).rglob('*.py'))},
                    protocol='Commit all choices; generate every feasible action with paired seeds; score committed actions.',
                    completed_states=0, completed_action_forks=0, errors=0)
    write_json(destination / 'manifest.json', manifest)
    try:
        for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype'):
            if backend.metadata.get(key) != source.get(key):
                raise ValueError('Frozen reasoner identity mismatch: ' + key)
        for package, version in source['versions'].items():
            if backend.metadata['versions'].get(package) != version:
                raise ValueError('Original runtime version mismatch: ' + package)
        with (destination / 'states.jsonl').open('x') as states, (destination / 'rollouts.jsonl').open('x') as rollouts, \
             (destination / 'records.jsonl').open('x') as records, (destination / 'errors.jsonl').open('x') as errors:
            for problem in problems:
                dataset = 'math500' if problem.id.startswith('math500:') else 'gsm8k'
                for seed in config.seeds:
                    if deadline_epoch and time.time() > deadline_epoch - 120:
                        raise TimeoutError('Bounded acquisition deadline reached; partial run retained')
                    try:
                        state = checkpoint(backend, problem, spec['checkpoints'][0], spec['remaining_tokens'], seed)
                    except Exception as exc:
                        append(errors, dict(problem_id=problem.id, seed=seed, stage='checkpoint', error=str(exc)))
                        raise
                    before = time.perf_counter()
                    allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                    eligibility_s = time.perf_counter() - before
                    choices = commit_choices(adapter, state, allowed, candidates, seed)
                    item = dict(state_id=state.id, state=state.to_dict(), eligible=allowed,
                                choices=choices, eligibility_s=eligibility_s, committed_utc=utc())
                    append(states, item)  # Durable commitment BEFORE the first action generation.
                    action_seed = derived_seed(seed, state.id, 'online')
                    outcomes = {}
                    # Randomized execution order avoids a systematic latency-order effect.
                    order = list(allowed)
                    random.Random(derived_seed(seed, state.id, 'fork_order')).shuffle(order)
                    for action in order:
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            action_seed, spec['actions']), problem)
                        row.update(prefix_seed=seed, repeat=0, fixture_only=False, generated_utc=utc())
                        append(rollouts, row)
                        outcomes[action] = row
                        manifest['completed_action_forks'] += 1
                        if not row['cost']['complete'] or row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold'):
                            append(errors, dict(state_id=state.id, action=action, status=row['status'], error=row.get('error')))
                            manifest['errors'] += 1
                    for name, choice in choices.items():
                        record = deployment_record(choice, outcomes[choice['action']], state, seed, eligibility_s, dataset)
                        append(records, {'configuration': name, **record})
                    manifest['completed_states'] += 1
                    manifest['acquisition_wall_s'] = time.perf_counter() - start
                    write_json(destination / 'manifest.json', manifest)
                    print(json.dumps({'event': 'episode_complete', 'problem_id': problem.id, 'seed': seed,
                                      'states': manifest['completed_states'], 'forks': manifest['completed_action_forks'],
                                      'wall_s': manifest['acquisition_wall_s']}), flush=True)
            manifest['status'] = 'complete' if not manifest['errors'] else 'complete_with_errors'
    except BaseException as exc:
        manifest.update(status='interrupted_or_rejected', failure=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        manifest.update(acquisition_wall_s=time.perf_counter() - start, finished_utc=utc())
        write_json(destination / 'manifest.json', manifest)
    report = summarize(destination)
    if reference_plan is not None and report['score_ready_for_reporting']:
        from stochastic_voc.reference import collect
        reference = collect(backend, destination, reference_plan, adapter, problems, config, spec, deadline_epoch)
        report['independent_reference_complete'] = reference['status'] == 'complete'
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--selection', required=True)
    p.add_argument('--selection-sha256', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--deadline-epoch', type=float)
    a = p.parse_args()
    report = run(a.config, a.selection, a.output, selection_sha256=a.selection_sha256, deadline_epoch=a.deadline_epoch)
    print(json.dumps({'event': 'online_complete', 'ready': report['score_ready_for_reporting'],
                      'output': a.output, 'acquisition': report['acquisition']}), flush=True)


if __name__ == '__main__':
    main()
