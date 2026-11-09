"""Freeze a secondary policy's choices BEFORE opening sealed test outcomes."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .model import load_controller
from .pipeline import new_output, write_json
from .state import State, eligible, VERIFICATION_PROTOCOL


def load_choices(comparison, sealed):
    comparison, sealed = Path(comparison), Path(sealed)
    metadata = json.loads((sealed/'manifest.json').read_text())
    for path, key in ((comparison/'manifest.json', 'comparison_manifest_sha256'),
                      (comparison/'states.jsonl', 'comparison_states_sha256'),
                      (sealed/'choices.jsonl', 'choices_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[key]:
            raise ValueError(f'Sealed choices provenance mismatch: {key}')
    rows = [json.loads(line) for line in (sealed/'choices.jsonl').read_text().splitlines() if line.strip()]
    indexed = {r['state_id']: r for r in rows}
    states = [json.loads(line) for line in (comparison/'states.jsonl').read_text().splitlines() if line.strip()]
    if len(indexed) != len(rows) or set(indexed) != {r['state_id'] for r in states}:
        raise ValueError('Sealed choices membership mismatch')
    if any(indexed[r['state_id']]['action'] not in r['eligible'] for r in states):
        raise ValueError('Sealed choice ineligible')
    return metadata, indexed


def seal_choices(comparison, model_path, output, name=None):
    comparison = Path(comparison)
    content = Path(model_path).read_bytes()
    model = load_controller(json.loads(content))
    manifest_bytes = (comparison/'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['purpose'] != 'compare' or manifest['status'] != 'complete':
        raise ValueError('Need a complete sealed comparison')
    source = model.artifact['collection_manifest']
    expected_name = f"VoC_r{source['settings']['repeats']}_lambda_{model.artifact['penalty']:g}"
    if name is not None and name != expected_name:
        raise ValueError('Secondary policy name must reflect its repeats and penalty')
    name = expected_name
    for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype'):
        if manifest['model'].get(key) != source['model'].get(key):
            raise ValueError(f'Secondary policy model mismatch: {key}')
    for key in ('sampling', 'answer_budget'):
        if manifest['run_config'][key] != source['run_config'][key]:
            raise ValueError(f'Secondary inference mismatch: {key}')
    for key in ('checkpoints', 'remaining_tokens', 'remaining_budgets', 'step_tokens', 'actions'):
        if manifest['settings'][key] != source['settings'][key]:
            raise ValueError(f'Secondary budget mismatch: {key}')
    if source.get('verification_protocol', 1) != VERIFICATION_PROTOCOL:
        raise ValueError('Verification mismatch')
    if manifest['fixture_only'] != model.artifact['fixture_only']:
        raise ValueError('Fixture provenance mismatch')
    if name in manifest['frozen_models']:
        raise ValueError('Secondary name collides with a primary policy')
    # Intentionally NEVER open rollouts.jsonl or summary.json here.
    states_bytes = (comparison/'states.jsonl').read_bytes()
    states = [json.loads(line) for line in states_bytes.splitlines() if line.strip()]
    if len(states) != len(manifest['dataset']['ids']):
        raise ValueError('Missing sealed states')
    if (len({r['state_id'] for r in states}) != len(states) or
            {r['state']['problem_id'] for r in states} != set(manifest['dataset']['ids'])):
        raise ValueError('Sealed state membership mismatch')
    forbidden = set(model.artifact['training_questions'] + model.artifact['validation_questions'])
    if any(' '.join(item['state']['question'].split()) in forbidden for item in states):
        raise ValueError('Secondary comparison overlaps fitting/calibration')
    destination = new_output(output)
    with (destination/'choices.jsonl').open('x') as handle:
        for item in states:
            state = State.from_dict(item['state'])
            if state.id != item['state_id']:
                raise ValueError('Sealed state identity mismatch')
            allowed = eligible(state, manifest['settings']['step_tokens'],
                               manifest['run_config']['answer_budget'], manifest['settings']['actions'])
            if allowed != item['eligible']:
                raise ValueError('Sealed eligibility mismatch')
            before = time.perf_counter()
            action, predictions = model.choose(state, allowed, conservative=True)
            handle.write(json.dumps({'state_id': state.id, 'action': action,
                                      'controller_s': time.perf_counter()-before, 'predictions': predictions})+'\n')
            handle.flush()
    report = {'name': name, 'model_sha256': hashlib.sha256(content).hexdigest(),
              'penalty': model.artifact['penalty'],
              'comparison_manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
              'comparison_states_sha256': hashlib.sha256(states_bytes).hexdigest(),
              'choices_sha256': hashlib.sha256((destination/'choices.jsonl').read_bytes()).hexdigest(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'training_repeats': source['settings']['repeats'],
              'protocol': 'Secondary model trained without test outcomes. Choices sealed without opening rollout/summary files. Outcome-table replay, not additional online generations.',
              'timing_note': 'Controller measured on resumed VM; action latencies reused from original comparison session.'}
    write_json(destination/'manifest.json', report)
    return report
