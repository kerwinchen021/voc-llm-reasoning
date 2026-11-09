from __future__ import annotations

import json
import hashlib
import time
from pathlib import Path

from voc_baseline.inference import derived_seed
from .actions import execute
from .pipeline import grade, initialize, utility, write_json
from .state import VERIFICATION_PROTOCOL, checkpoint, eligible


def preflight(model, config, spec, problems):
    artifact = model.artifact
    if artifact['fixture_only'] != (config.backend == 'fixture'):
        raise ValueError('Fixture controller and real inference cannot be mixed')
    source = artifact['collection_manifest']
    if source.get('verification_protocol', 1) != VERIFICATION_PROTOCOL:
        raise ValueError('Verification protocol changed; recollect before online evaluation')
    if spec['remaining_tokens'] not in source['settings'].get('remaining_budgets', [source['settings']['remaining_tokens']]):
        raise ValueError('Evaluation remaining budget was not collected for training')
    if spec['remaining_budgets'] != [spec['remaining_tokens']]:
        raise ValueError('Online evaluation requires a single remaining budget')
    if spec['step_tokens'] != source['settings']['step_tokens']:
        raise ValueError('Controller budget mismatch: step_tokens')
    if spec['checkpoints'][0] not in source['settings']['checkpoints']:
        raise ValueError('Evaluation checkpoint was not collected for training')
    for key in ('sampling', 'answer_budget'):
        if config.to_dict()[key] != source['run_config'][key]:
            raise ValueError(f'Controller inference mismatch: {key}')
    if len(spec['checkpoints']) != 1:
        raise ValueError('Online evaluation requires one preselected checkpoint per problem')
    forbidden = set(artifact['training_questions'] + artifact['validation_questions'])
    if any(' '.join(p.question.split()) in forbidden for p in problems):
        raise ValueError('Evaluation overlaps controller fitting/calibration questions')


def _evaluate(config_path, model, output, conservative=True):
    config, spec, problems, backend, output, manifest = initialize(
        config_path, output, 'evaluate', preflight=lambda c, s, p: preflight(model, c, s, p))
    artifact = model.artifact
    source = artifact['collection_manifest']
    manifest['controller_sha256'] = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()
    for key in ('model_id', 'resolved_revision', 'chat_template_sha256'):
        if manifest['model'].get(key) != source['model'].get(key):
            raise ValueError(f'Controller model mismatch: {key}')
    records = []
    failures = []
    manifest.update(conservative=conservative, controller=artifact['hyperparameters'])
    try:
        with (output / 'records.jsonl').open('x') as handle:
            for problem in problems:
                for seed in config.seeds:
                    try:
                        state = checkpoint(backend, problem, spec['checkpoints'][0], spec['remaining_tokens'], seed)
                    except Exception as exc:
                        row = {'problem_id': problem.id, 'seed': seed, 'status': 'checkpoint_error',
                               'error': str(exc), 'correct': False}
                        failures.append(row)
                        handle.write(json.dumps(row)+'\n')
                        handle.flush()
                        continue
                    started = time.perf_counter()
                    allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                    action, prediction = model.choose(state, allowed, conservative)
                    controller_s = time.perf_counter()-started
                    row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                        derived_seed(seed, state.id, 'online'), spec['actions']), problem)
                    row.update(predictions=prediction, fixture_only=backend.fixture_only)
                    row['cost']['controller_s'] = controller_s
                    row['cost']['full_generated_tokens'] = len(state.reasoning)+row['cost']['generated_tokens']
                    row['cost']['full_input_tokens_submitted'] = len(state.prompt)+row['cost']['input_tokens_submitted']
                    row['cost']['full_inference_s'] = state.prefix_s+row['cost']['inference_s']
                    row['cost']['full_solver_s'] = state.prefix_wall_s+row['cost']['solver_s']+controller_s
                    records.append(row)
                    handle.write(json.dumps(row)+'\n')
                    handle.flush()
        n = len(records)+len(failures)
        complete = [r for r in records if r['cost']['complete']]
        errors = len(failures)+sum(r['status'] in ('runtime_error', 'grading_error', 'unresolved_gold') for r in records)
        summary = {'penalty': artifact['penalty'], 'seconds_weight': artifact['seconds_weight'],
                   'mean_incremental_utility_complete': sum(utility(r, artifact['penalty'], artifact['seconds_weight']) for r in complete)/len(complete) if complete else None,
                   'attempts': n, 'checkpoint_errors': len(failures), 'errors': errors,
                   'accuracy': sum(r['correct'] for r in records)/n,
                   'fully_measured_attempts': len(complete),
                   'mean_full_generated_tokens_complete': sum(r['cost']['full_generated_tokens'] for r in complete)/len(complete) if complete else None,
                   'mean_full_solver_s_complete': sum(r['cost']['full_solver_s'] for r in complete)/len(complete) if complete else None,
                   'mean_controller_s': sum(r['cost']['controller_s'] for r in records)/len(records) if records else None,
                   'action_counts': {a: sum(r['action']==a for r in records) for a in artifact['trained_actions']},
                   'fixture_only': backend.fixture_only,
                   'score_ready_for_reporting': config.purpose=='evaluation' and not backend.fixture_only and not errors,
                   'note': 'Single decision then finalization; compare identical checkpoint/action budgets. Checkpoint failures have unknown compute.'}
        write_json(output / 'summary.json', summary)
        manifest['status'] = 'complete' if not errors else 'complete_with_errors'
    except BaseException:
        manifest['status'] = 'interrupted'
        raise
    finally:
        write_json(output / 'manifest.json', manifest)
    return summary


def offline_report(model, items):
    """Rollout-target diagnostics on validation, NOT online policy accuracy."""
    rows = [r for r in items if r['partition']=='validation']
    if not rows:
        raise ValueError('No validation states')
    from .state import State
    regrets, errors, coverage, counts = [], [], [], {}
    for row in rows:
        action, predictions = model.choose(State.from_dict(row['state']), row['eligible'])
        supported = [a for a in row['q'] if a in predictions]
        regrets.append(max(row['q'].values())-row['q'][action])
        counts[action] = counts.get(action, 0)+1
        for a in supported:
            errors.append((predictions[a]['mean']-row['q'][a])**2)
            coverage.append(predictions[a]['lower'] <= row['q'][a] <= predictions[a]['upper'])
    return {'validation_states': len(rows), 'mean_empirical_oracle_regret': sum(regrets)/len(regrets),
            'value_rmse': (sum(errors)/len(errors))**0.5,
            'empirical_interval_coverage': sum(coverage)/len(coverage), 'action_counts': counts,
            'note': 'Calibration-set diagnostics versus a noisy sampled one-step oracle; not independent test results or online accuracy'}


def evaluate(config_path, model, output, conservative=True):
    destination = Path(output)
    existing_run = destination.exists() and any(destination.iterdir())
    try:
        return _evaluate(config_path, model, output, conservative)
    except BaseException:
        path = Path(output) / 'manifest.json'
        if not existing_run and path.exists():
            manifest = json.loads(path.read_text())
            if manifest.get('status') == 'running':
                manifest['status'] = 'interrupted_or_rejected'
                write_json(path, manifest)
        raise
