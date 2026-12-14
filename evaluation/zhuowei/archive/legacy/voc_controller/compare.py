"""Frozen single-decision policy comparison on new questions.

Each policy commits its action before any outcome from that question is generated.
Paired action outcomes are shared across policies, never fitted on test labels.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from voc_baseline.inference import derived_seed
from .actions import execute
from .evaluate import preflight
from .model import load_controller
from .pipeline import grade, initialize, read_jsonl, write_json
from .state import State, checkpoint, eligible
from .tradeoff import _fixed, _replay, _summary, paired_comparison, randomized_frontier


def comparison_input_hashes(directory):
    hashes = {}
    for filename in ("manifest.json", "states.jsonl", "rollouts.jsonl", "errors.jsonl"):
        digest = hashlib.sha256()
        with (directory / filename).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[filename] = digest.hexdigest()
    return hashes


def summarize(directory, bootstrap_samples=20000):
    """Replay recorded choices; this function never trains or chooses new actions."""
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['purpose'] != 'compare':
        raise ValueError('Expected a frozen-policy comparison')
    items = read_jsonl(directory/'states.jsonl')
    raw = read_jsonl(directory/'rollouts.jsonl')
    errors = read_jsonl(directory/'errors.jsonl')
    ready = (manifest['status'] == 'complete' and not errors and
             all(r['cost']['complete'] and r['status'] in ('ok', 'invalid_answer', 'premature_eos') for r in raw))
    summary = {'independent_of_fitting_questions': True, 'fixture_only': manifest['fixture_only'],
               'inputs_sha256': comparison_input_hashes(directory),
               'postprocessing_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'score_ready_for_reporting': ready and not manifest['fixture_only'],
               'saved_questions': len(items), 'checkpoint_errors': len(errors),
               'planned_questions': len(manifest['dataset']['ids']),
               'note': 'Frozen one-decision policies, shared paired outcomes. Repeats are not independent questions. No final claim of proposal-wide superiority.',
               'cost_note': 'Full checkpoint + selected action + eligibility + measured controller latency. Generated tokens remain a proxy; input tokens and tool costs separate. Experiment-wide fork cost is not per-policy deployment cost.',
               'experiment_generated_tokens': sum(len(r['state']['reasoning']) for r in items) + sum(r['cost']['generated_tokens'] for r in raw) +
                   sum(p.get('overhead', {}).get('generated_tokens', 0) for r in items for p in r['policies'].values()),
               'policies': [], 'paired_vs_continue': {}, 'randomized_fixed_frontier_names': []}
    # Partial/incomplete runs preserve all errors and are never silently scored.
    if not ready:
        summary['note'] += ' Incomplete/error run: no policy curve computed.'
        write_json(directory/'summary.json', summary)
        return summary
    if not items or len(items) != summary['planned_questions']:
        raise ValueError('Comparison missing planned questions')
    if len({r['state_id'] for r in items}) != len(items):
        raise ValueError('Duplicate comparison states')
    outcomes, seen = {}, set()
    indexed = {r['state_id']: r for r in items}
    repeats = manifest['settings']['repeats']
    for row in raw:
        key = (row['state_id'], row['action'], row['repeat'])
        item = indexed.get(row['state_id'])
        if (key in seen or item is None or row['action'] not in item['eligible'] or
                row['problem_id'] != item['state']['problem_id'] or type(row['correct']) is not bool or
                type(row['repeat']) is not int or not 0 <= row['repeat'] < repeats):
            raise ValueError('Duplicate or mismatched comparison outcome')
        seen.add(key)
        outcomes.setdefault((row['state_id'], row['action']), []).append(row)
    for item in items:
        for action in item['eligible']:
            samples = outcomes.get((item['state_id'], action), [])
            if len(samples) != repeats:
                raise ValueError('Missing paired action repeats')
            stop = {r['repeat']: r['seed'] for r in outcomes[(item['state_id'], 'STOP')]}
            if any(r['seed'] != stop[r['repeat']] for r in samples):
                raise ValueError('Paired comparison seed mismatch')
    policies = _fixed(items, outcomes)
    fixed_names = list(policies)
    for name in manifest['frozen_models']:
        policies[name] = _replay(items, outcomes, lambda item, n=name:
                                 (item['policies'][n]['action'], item['policies'][n]['controller_s'],
                                  item['policies'][n].get('overhead', {})))
    # Charge common overhead to every policy before computing ANY paired delta.
    for rows in policies.values():
        for item, row in zip(items, rows):
            row['full_solver_s'] += item['eligibility_s'] + row['controller_s_cpu']
    for name, rows in policies.items():
        point = _summary(name, rows)
        point['mean_controller_s'] = point.pop('mean_controller_s_cpu')
        summary['policies'].append(point)
        if name != 'CONTINUE_ELSE_STOP':
            summary['paired_vs_continue'][name] = paired_comparison(
                rows, policies['CONTINUE_ELSE_STOP'], samples=bootstrap_samples)
    fixed_points = [r for r in summary['policies'] if r['name'] in fixed_names]
    summary['randomized_fixed_frontier_names'] = [p['name'] for p in randomized_frontier(fixed_points)]
    summary['bootstrap'] = {'unit': 'question', 'samples': bootstrap_samples, 'seed': 42,
                            'note': 'Paired exploratory pointwise intervals; not simultaneous confidence bands across policies.'}
    write_json(directory/'summary.json', summary)
    return summary


def compare(config_path, model_paths, output, meta=False):
    frozen = {}
    for path in model_paths:
        content = Path(path).read_bytes()
        model = load_controller(json.loads(content))
        name = model.artifact.get('policy_name', f"VoC_lambda_{model.artifact['penalty']:g}")
        if name in frozen:
            raise ValueError('Specify unique frozen policy names')
        frozen[name] = (model, hashlib.sha256(content).hexdigest())
    if not frozen:
        raise ValueError('At least one frozen controller is required')

    def check(config, spec, problems):
        if config.purpose != 'evaluation' and config.backend != 'fixture':
            raise ValueError('Frozen comparison requires evaluation purpose')
        if len(config.seeds) != 1:
            raise ValueError('Use one prefix seed per independent question in this comparison')
        for model, _ in frozen.values():
            preflight(model, config, spec, problems)
    config, spec, problems, backend, destination, manifest = initialize(
        config_path, output, 'compare', preflight=check)
    manifest['sealed_test_not_for_training'] = True
    manifest['frozen_models'] = {name: {'sha256': digest, 'penalty': model.artifact['penalty'],
                                      'conservative': True, 'family': model.artifact.get('family', 'legacy')}
                                 for name, (model, digest) in frozen.items()}
    if meta:
        from .meta import descriptor
        manifest['frozen_models']['SelfAssess_lambda_0.1'] = descriptor()
    manifest['selection_protocol'] = 'All policies choose before any action outcome on each question; no test-label fitting.'
    write_json(destination/'manifest.json', manifest)
    started = time.perf_counter()
    counts = {'states': 0, 'rollouts': 0, 'checkpoint_errors': 0, 'rollout_errors': 0}
    try:
        for model, _ in frozen.values():
            source = model.artifact['collection_manifest']['model']
            for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype'):
                if backend.metadata.get(key) != source.get(key):
                    raise ValueError(f'Frozen controller model mismatch: {key}')
        with (destination/'states.jsonl').open('x') as states, (destination/'rollouts.jsonl').open('x') as rollouts, (destination/'errors.jsonl').open('x') as errors:
            for problem in problems:
                prefix_seed = config.seeds[0]
                try:
                    state = checkpoint(backend, problem, spec['checkpoints'][0], spec['remaining_tokens'], prefix_seed)
                except Exception as exc:
                    errors.write(json.dumps({'problem_id': problem.id, 'error': str(exc)})+'\n')
                    errors.flush()
                    counts['checkpoint_errors'] += 1
                    continue
                before = time.perf_counter()
                allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                eligibility_s = time.perf_counter()-before
                choices = {}
                for name, (model, _) in frozen.items():
                    before = time.perf_counter()
                    action, predictions = model.choose(state, allowed, conservative=True)
                    choices[name] = {'action': action, 'controller_s': time.perf_counter()-before,
                                     'predictions': predictions}
                if meta:
                    from .meta import decide
                    choices['SelfAssess_lambda_0.1'] = decide(backend, state, allowed)
                # Commit choices to disk before observing any paired outcomes.
                states.write(json.dumps({'state_id': state.id, 'state': state.to_dict(),
                                         'eligible': allowed, 'eligibility_s': eligibility_s,
                                         'policies': choices})+'\n')
                states.flush()
                counts['states'] += 1
                for repeat in range(spec['repeats']):
                    seed = derived_seed(prefix_seed, state.id, f'rollout:{repeat}')
                    for action in allowed:
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            seed, spec['actions']), problem)
                        row.update(repeat=repeat, fixture_only=backend.fixture_only)
                        rollouts.write(json.dumps(row)+'\n')
                        rollouts.flush()
                        counts['rollouts'] += 1
                        counts['rollout_errors'] += row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold')
                manifest.update(counts=dict(counts), comparison_wall_s=time.perf_counter()-started)
                write_json(destination/'manifest.json', manifest)
                print(f"comparison_problem_done={problem.id} states={counts['states']} rollouts={counts['rollouts']}", flush=True)
        manifest['status'] = 'complete' if not counts['checkpoint_errors'] and not counts['rollout_errors'] else 'complete_with_errors'
    except BaseException:
        manifest['status'] = 'interrupted_or_rejected'
        raise
    finally:
        manifest.update(counts=dict(counts), comparison_wall_s=time.perf_counter()-started)
        write_json(destination/'manifest.json', manifest)
    return summarize(destination)
