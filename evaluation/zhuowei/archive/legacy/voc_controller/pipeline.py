from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

from voc_baseline.config import load_config
from voc_baseline.data import load_problems, partition_for
from voc_baseline.grading import ensure_graders, grade_answer
from voc_baseline.inference import FixtureBackend, HFBackend, PROMPT, derived_seed
from .actions import execute
from .state import ACTIONS, FEATURES, VERIFICATION_PROTOCOL, State, checkpoint, eligible, features


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def new_output(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise ValueError('Output directory must be empty; preserve prior runs')
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings(path):
    raw = json.loads(Path(path).read_text())
    allowed = {'run_config', 'checkpoints', 'remaining_tokens', 'step_tokens', 'repeats', 'actions', 'remaining_budgets'}
    if set(raw) - allowed:
        raise ValueError(f'Unknown settings: {set(raw) - allowed}')
    config = load_config(Path(path).parent / raw['run_config'])
    for name in ('remaining_tokens', 'step_tokens', 'repeats'):
        if type(raw[name]) is not int or raw[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    cps = raw['checkpoints']
    if not cps or len(set(cps)) != len(cps) or any(type(x) is not int or x <= 0 for x in cps):
        raise ValueError('checkpoints must be unique positive integers')
    actions = raw.get('actions', list(ACTIONS))
    if len(set(actions)) != len(actions) or 'STOP' not in actions or set(actions) - set(ACTIONS):
        raise ValueError('Actions must be unique, known, and include STOP')
    if raw['remaining_tokens'] < config.answer_budget:
        raise ValueError('remaining_tokens must cover final-answer tokens')
    budgets = raw.get('remaining_budgets', [raw['remaining_tokens']])
    if (not budgets or len(set(budgets)) != len(budgets) or
            any(type(b) is not int or b < config.answer_budget for b in budgets)):
        raise ValueError('remaining_budgets must be unique integers covering final-answer tokens')
    raw['remaining_budgets'] = budgets
    raw['actions'] = actions
    return config, raw


def initialize(path, output, purpose, preflight=None):
    config, spec = settings(path)
    if purpose == 'collect' and (config.purpose == 'evaluation' or config.data.split == 'test'):
        raise ValueError('Never collect controller training labels on held-out test data')
    problems, data = load_problems(config.data)
    ensure_graders({p.grader for p in problems})
    if preflight is not None:
        preflight(config, spec, problems)
    output = new_output(output)
    if config.backend == 'vllm':
        from voc_baseline.vllm_backend import VLLMBackend
        backend = VLLMBackend(config.model, config.sampling)
    else:
        backend = FixtureBackend() if config.backend == 'fixture' else HFBackend(config.model, config.sampling)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        recorded = Path(__file__).parent.parent/'SOURCE_COMMIT'
        commit = recorded.read_text().strip() if recorded.exists() else None
    source = hashlib.sha256()
    for package in ('voc_controller', 'voc_baseline'):
        for file in sorted((Path(__file__).parent.parent / package).glob('*.py')):
            source.update(file.name.encode() + file.read_bytes())
    manifest = {'schema_version': 1, 'status': 'running', 'purpose': purpose,
                'prompt_template': PROMPT, 'versions': {},
                'graders': sorted({p.grader for p in problems}),
                'verification_protocol': VERIFICATION_PROTOCOL,
                'fixture_only': backend.fixture_only, 'model': backend.metadata,
                'run_config': config.to_dict(), 'settings': spec, 'dataset': data,
                'git_commit': commit, 'source_sha256': source.hexdigest(),
                'python': platform.python_version(), 'features': FEATURES,
                'downstream_policy': 'one action, then forced finalization; one decision per problem at evaluation',
                'cost_convention': 'incremental generated tokens / 1024 + tool/controller seconds * seconds_weight; full raw costs retained'}
    if 'math' in manifest['graders']:
        manifest['versions']['math-verify'] = importlib.metadata.version('math-verify')
    write_json(output / 'manifest.json', manifest)
    return config, spec, problems, backend, output, manifest


def grade(row, problem):
    row['correct'] = False
    if row['answer'] is not None:
        try:
            result = grade_answer(row['answer']['text'], problem.answer, problem.grader)
            row.update(asdict(result))
        except Exception as exc:
            row.update(status='grading_error', error=f'{type(exc).__name__}: {exc}')
    return row


def collect(config_path, output):
    config, spec, problems, backend, output, manifest = initialize(config_path, output, 'collect')
    started = time.perf_counter()
    seen_states = set()
    counts = {'states': 0, 'rollouts': 0, 'checkpoint_errors': 0, 'rollout_errors': 0}
    try:
        with (output / 'states.jsonl').open('x') as states, (output / 'rollouts.jsonl').open('x') as rows, (output / 'errors.jsonl').open('x') as errors:
            for problem in problems:
                for prefix_seed in config.seeds:
                    for tokens in spec['checkpoints']:
                        try:
                            state = checkpoint(backend, problem, tokens, spec['remaining_tokens'], prefix_seed)
                        except Exception as exc:
                            errors.write(json.dumps({'problem_id': problem.id, 'checkpoint': tokens,
                                         'seed': prefix_seed, 'error': str(exc)}) + '\n')
                            errors.flush()
                            counts['checkpoint_errors'] += 1
                            continue
                        for remaining in spec['remaining_budgets']:
                            state = replace(state, remaining=remaining)
                            if state.id in seen_states:
                                continue
                            seen_states.add(state.id)
                            allowed = eligible(state, spec['step_tokens'], config.answer_budget, spec['actions'])
                            item = {'state_id': state.id, 'state': state.to_dict(), 'features': features(state),
                                    'partition': partition_for(problem.question), 'eligible': allowed,
                                    'fixture_only': backend.fixture_only}
                            states.write(json.dumps(item) + '\n')
                            states.flush()
                            counts['states'] += 1
                            for repeat in range(spec['repeats']):
                                seed = derived_seed(prefix_seed, state.id, f'rollout:{repeat}')
                                for action in allowed:
                                    row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget, seed, spec['actions']), problem)
                                    row.update(repeat=repeat, fixture_only=backend.fixture_only)
                                    rows.write(json.dumps(row) + '\n')
                                    rows.flush()
                                    counts['rollouts'] += 1
                                    counts['rollout_errors'] += row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold')

                        manifest.update(counts=dict(counts), collection_wall_s=time.perf_counter()-started)
                        write_json(output / 'manifest.json', manifest)
                    print(f"problem_done={problem.id} states={counts['states']} rollouts={counts['rollouts']}", flush=True)
        manifest['status'] = 'complete' if not counts['checkpoint_errors'] and not counts['rollout_errors'] else 'complete_with_errors'
    except BaseException:
        manifest['status'] = 'interrupted'
        raise
    finally:
        manifest['collection_wall_s'] = time.perf_counter()-started
        manifest['counts'] = counts
        write_json(output / 'manifest.json', manifest)
    return manifest


def utility(row, penalty, seconds_weight=0.0):
    return float(row['correct']) - penalty * (row['cost']['generated_tokens'] / 1024 +
                                             seconds_weight * (row['cost']['tool_s'] + row['cost'].get('controller_s', 0)))


def targets(directory, penalty, seconds_weight):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest['purpose'] != 'collect' or manifest['status'] != 'complete':
        raise ValueError('Training requires a complete, error-free collection manifest')
    if manifest.get('verification_protocol', 1) not in (1, VERIFICATION_PROTOCOL):
        raise ValueError('Unknown verification protocol')
    states = read_jsonl(directory / 'states.jsonl')
    rows = read_jsonl(directory / 'rollouts.jsonl')
    if not states or len({s['state_id'] for s in states}) != len(states):
        raise ValueError('Empty or duplicate saved states')
    indexed = {s['state_id']: s for s in states}
    for item in states:
        state = State.from_dict(item['state'])
        saved = item.get('features')
        expected = features(state, manifest.get('verification_protocol', 1))
        # Linux/macOS libm can differ by an ulp for log1p. Keep the saved values
        # for fitting, while rejecting nonfinite, malformed or changed features.
        feature_match = (isinstance(saved, list) and len(saved) == len(expected) and
                         all(type(b) in (int, float) and math.isfinite(b) and
                             math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                             for a, b in zip(expected, saved)))
        if (state.id != item['state_id'] or not feature_match or
                partition_for(state.question) != item['partition']):
            raise ValueError('State identity, causal features, or question split mismatch')
    groups = {}
    seen = set()
    for row in rows:
        key = (row['state_id'], row['action'], row['repeat'])
        item = indexed.get(row['state_id'])
        if (item is None or row['action'] not in item['eligible'] or
                row['problem_id'] != item['state']['problem_id'] or
                type(row['repeat']) is not int or not 0 <= row['repeat'] < manifest['settings']['repeats']):
            raise ValueError('Orphan, ineligible, or mismatched rollout')
        if type(row.get('correct')) is not bool or row.get('fixture_only') != manifest['fixture_only']:
            raise ValueError('Correctness must be boolean and fixture provenance must match')
        for field in ('generated_tokens', 'tool_s'):
            value = row['cost'][field]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid measured cost')
        if key in seen or not row['cost']['complete'] or row['status'] not in ('ok', 'invalid_answer', 'premature_eos'):
            raise ValueError('Duplicate, incomplete, or ungradable rollout')
        seen.add(key)
        groups.setdefault((row['state_id'], row['action']), []).append(row)
    result = []
    for item in states:
        q, se = {}, {}
        for action in item['eligible']:
            samples = groups.get((item['state_id'], action), [])
            if len(samples) != manifest['settings']['repeats']:
                raise ValueError('Missing action repeats')
            values = [utility(r, penalty, seconds_weight) for r in samples]
            mean = sum(values) / len(values)
            q[action] = mean
            se[action] = (sum((v - mean)**2 for v in values) / (len(values) - 1) / len(values))**0.5 if len(values) > 1 else None
        stop = {r['repeat']: r for r in groups.get((item['state_id'], 'STOP'), [])}
        advantages = {}
        for action in item['eligible']:
            if action == 'STOP':
                continue
            differences = []
            for row in groups[(item['state_id'], action)]:
                reference = stop[row['repeat']]
                if row['seed'] != reference['seed']:
                    raise ValueError('Paired actions must share rollout seeds')
                differences.append(utility(row, penalty, seconds_weight)-utility(reference, penalty, seconds_weight))
            mean = sum(differences)/len(differences)
            error = (sum((v-mean)**2 for v in differences)/(len(differences)-1)/len(differences))**0.5 if len(differences)>1 else None
            advantages[action] = {'mean': mean, 'standard_error': error, 'repeats': len(differences)}
        result.append({**item, 'q': q, 'standard_error': se, 'advantages': advantages})
    return result, manifest


def diagnostics(items):
    """Describe label coverage before interpreting a trained controller."""
    counts = {a: sum(a in r['q'] for r in items) for a in ACTIONS}
    gaps = {}
    for action in ACTIONS[1:]:
        samples = [r['advantages'][action] for r in items if action in r.get('advantages', {})]
        if samples:
            gaps[action] = {'states': len(samples),
                            'positive_mean_fraction': sum(s['mean']>0 for s in samples)/len(samples),
                            'mean_advantage': sum(s['mean'] for s in samples)/len(samples),
                            'mean_paired_standard_error': sum(s['standard_error'] for s in samples)/len(samples)
                            if all(s['standard_error'] is not None for s in samples) else None}
    return {'states': len(items), 'questions': len({' '.join(r['state']['question'].split()) for r in items}),
            'eligible_action_states': counts, 'remaining_budgets': sorted({r['state']['remaining'] for r in items}),
            'paired_advantages': gaps,
            'warnings': ['A single remaining budget cannot validate budget-awareness benefits']
            if len({r['state']['remaining'] for r in items}) == 1 else [],
            'note': 'Positive sampled advantage is a noisy label diagnostic, not a policy improvement claim'}
