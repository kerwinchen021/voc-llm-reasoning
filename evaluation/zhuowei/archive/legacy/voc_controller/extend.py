"""Add rollout repeats to identical saved TRAINING prefixes; never regenerate them."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from voc_baseline.inference import derived_seed
from .actions import execute
from .pipeline import grade, initialize, read_jsonl, targets, write_json
from .state import State, VERIFICATION_PROTOCOL


def extend(config_path, parent, output):
    parent = Path(parent)
    items, source = targets(parent, 0., 0.)
    if source.get('verification_protocol', 1) != VERIFICATION_PROTOCOL:
        raise ValueError('Extension verification protocol mismatch')
    old_repeats = source['settings']['repeats']

    def preflight(config, spec, problems):
        if spec['repeats'] <= old_repeats:
            raise ValueError('Extension must add repeats')
        for key in ('checkpoints', 'remaining_tokens', 'remaining_budgets', 'step_tokens', 'actions'):
            if spec[key] != source['settings'][key]:
                raise ValueError(f'Extension changes intervention: {key}')
        for key in ('model', 'sampling', 'answer_budget', 'seeds', 'data'):
            if config.to_dict()[key] != source['run_config'][key]:
                raise ValueError(f'Extension changes inference/data: {key}')
        if [p.id for p in problems] != source['dataset']['ids']:
            raise ValueError('Extension dataset identity/order mismatch')
        questions = {p.id: p.question for p in problems}
        if any(questions.get(r['state']['problem_id']) != r['state']['question'] for r in items):
            raise ValueError('Extension question content mismatch')
    config, spec, problems, backend, destination, manifest = initialize(
        config_path, output, 'collect', preflight=preflight)
    manifest['parent_sha256'] = {name: hashlib.sha256((parent/name).read_bytes()).hexdigest()
                                  for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')}
    manifest['extension'] = {'old_repeats': old_repeats, 'new_repeats': spec['repeats'],
                             'prefix_policy': 'Exact saved token prefixes reused; no checkpoint generation.',
                             'parent_collection_wall_s': source.get('collection_wall_s')}
    original_rows = read_jsonl(parent/'rollouts.jsonl')
    manifest['reused_generated_tokens'] = (sum(len(r['state']['reasoning']) for r in items) +
                                           sum(r['cost']['generated_tokens'] for r in original_rows))
    counts = {'states': len(items), 'rollouts': len(original_rows), 'checkpoint_errors': 0,
              'rollout_errors': 0, 'fresh_rollouts': 0, 'fresh_generated_tokens': 0}
    started = time.perf_counter()
    try:
        for key in ('source', 'resolved_revision', 'fingerprint', 'sha256'):
            if manifest['dataset'].get(key) != source['dataset'].get(key):
                raise ValueError(f'Extension dataset snapshot mismatch: {key}')
        for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype', 'versions'):
            if backend.metadata.get(key) != source['model'].get(key):
                raise ValueError(f'Extension backend mismatch: {key}')
        (destination/'states.jsonl').write_bytes((parent/'states.jsonl').read_bytes())
        (destination/'errors.jsonl').write_text('')
        by_id = {p.id: p for p in problems}
        with (destination/'rollouts.jsonl').open('x') as handle:
            for row in original_rows:
                handle.write(json.dumps(row)+'\n')
            handle.flush()
            for item in items:
                state = State.from_dict(item['state'])
                for repeat in range(old_repeats, spec['repeats']):
                    seed = derived_seed(state.prefix_seed, state.id, f'rollout:{repeat}')
                    for action in item['eligible']:
                        row = grade(execute(backend, state, action, spec['step_tokens'], config.answer_budget,
                                            seed, spec['actions']), by_id[state.problem_id])
                        row.update(repeat=repeat, fixture_only=backend.fixture_only)
                        handle.write(json.dumps(row)+'\n')
                        handle.flush()
                        counts['rollouts'] += 1
                        counts['fresh_rollouts'] += 1
                        counts['fresh_generated_tokens'] += row['cost']['generated_tokens']
                        counts['rollout_errors'] += row['status'] in ('runtime_error', 'grading_error', 'unresolved_gold')
                manifest.update(counts=dict(counts), collection_wall_s=time.perf_counter()-started)
                write_json(destination/'manifest.json', manifest)
                print(f"extension_problem_done={state.problem_id} fresh_rollouts={counts['fresh_rollouts']}", flush=True)
        manifest['status'] = 'complete' if not counts['rollout_errors'] else 'complete_with_errors'
    except BaseException:
        manifest['status'] = 'interrupted_or_rejected'
        raise
    finally:
        manifest.update(counts=dict(counts), collection_wall_s=time.perf_counter()-started)
        manifest['total_training_generated_tokens'] = manifest['reused_generated_tokens'] + counts['fresh_generated_tokens']
        write_json(destination/'manifest.json', manifest)
    return manifest
