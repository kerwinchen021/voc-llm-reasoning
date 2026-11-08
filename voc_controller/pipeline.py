from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from voc_baseline.config import load_config
from voc_baseline.data import load_problems, partition_for
from voc_baseline.grading import ensure_graders, grade_answer
from voc_baseline.inference import FixtureBackend, HFBackend, derived_seed
from .actions import execute
from .state import ACTIONS, FEATURES, checkpoint, eligible, features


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
    allowed = {'run_config', 'checkpoints', 'remaining_tokens', 'step_tokens', 'repeats', 'actions'}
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
    if raw['remaining_tokens'] < raw['step_tokens'] + config.answer_budget:
        raise ValueError('remaining_tokens must cover one action step plus final answer')
    raw['actions'] = actions
    return config, raw


def initialize(path, output, purpose):
    config, spec = settings(path)
    if purpose == 'collect' and config.purpose == 'evaluation':
        raise ValueError('Never collect controller training labels on held-out test data')
    problems, data = load_problems(config.data)
    ensure_graders({p.grader for p in problems})
    output = new_output(output)
    backend = FixtureBackend() if config.backend == 'fixture' else HFBackend(config.model, config.sampling)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    source = hashlib.sha256()
    for package in ('voc_controller', 'voc_baseline'):
        for file in sorted((Path(__file__).parent.parent / package).glob('*.py')):
            source.update(file.name.encode() + file.read_bytes())
    manifest = {'schema_version': 1, 'status': 'running', 'purpose': purpose,
                'fixture_only': backend.fixture_only, 'model': backend.metadata,
                'run_config': config.to_dict(), 'settings': spec, 'dataset': data,
                'git_commit': commit, 'source_sha256': source.hexdigest(),
                'python': platform.python_version(), 'features': FEATURES,
                'downstream_policy': 'one action, then forced finalization; one decision per problem at evaluation',
                'cost_convention': 'incremental generated tokens / 1024 + tool/controller seconds * seconds_weight; full raw costs retained'}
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
                        print(f"states={counts['states']} rollouts={counts['rollouts']} problem={problem.id}", flush=True)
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
    states = read_jsonl(directory / 'states.jsonl')
    rows = read_jsonl(directory / 'rollouts.jsonl')
    groups = {}
    seen = set()
    for row in rows:
        key = (row['state_id'], row['action'], row['repeat'])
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
        result.append({**item, 'q': q, 'standard_error': se})
    return result, manifest
