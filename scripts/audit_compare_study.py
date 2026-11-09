"""Audit downloaded study files without rewriting the raw experiments.

Run only AFTER the secondary model/choice hashes have been committed. The
result describes provenance, paired sampling and completion, not significance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl
from voc_controller.seal import load_choices
from voc_controller.state import State, eligible


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_collection(directory, purpose):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    require(manifest['purpose'] == purpose and manifest['status'] == 'complete',
            'Wrong purpose or incomplete collection')
    require(manifest['fixture_only'] is False, 'Fixture is not an experiment')
    items = read_jsonl(directory/'states.jsonl')
    rows = read_jsonl(directory/'rollouts.jsonl')
    require(not read_jsonl(directory/'errors.jsonl'), 'Checkpoint errors present')
    indexed = {r['state_id']: r for r in items}
    require(len(indexed) == len(items) == len(manifest['dataset']['ids']), 'State membership mismatch')
    require({r['state']['problem_id'] for r in items} == set(manifest['dataset']['ids']),
            'Problem membership mismatch')
    expected = set()
    for item in items:
        state = State.from_dict(item['state'])
        require(state.id == item['state_id'], 'State token identity mismatch')
        allowed = eligible(state, manifest['settings']['step_tokens'],
                           manifest['run_config']['answer_budget'], manifest['settings']['actions'])
        require(allowed == item['eligible'], 'Eligibility mismatch')
        expected.update((state.id, a, r) for a in allowed
                        for r in range(manifest['settings']['repeats']))
    seen = set()
    for row in rows:
        key = row['state_id'], row['action'], row['repeat']
        require(key in expected and key not in seen, 'Duplicate or unexpected rollout')
        seen.add(key)
        state = State.from_dict(indexed[row['state_id']]['state'])
        require(row['problem_id'] == state.problem_id, 'Rollout question mismatch')
        require(row['seed'] == derived_seed(state.prefix_seed, state.id, f"rollout:{row['repeat']}"),
                'Paired rollout seed mismatch')
        require(row['cost']['complete'] and row['status'] in ('ok', 'invalid_answer', 'premature_eos'),
                'Incomplete or runtime-error rollout')
        require(type(row['correct']) is bool, 'Ungraded rollout')
    require(seen == expected, 'Missing paired rollouts')
    tokens = sum(len(r['state']['reasoning']) for r in items) + sum(r['cost']['generated_tokens'] for r in rows)
    answers = [r['answer'] for r in rows if r['answer']]
    verification_rows = [r for r in rows if r['verification'] is not None]
    report = {
        'sha256': {name: digest(directory/name) for name in ('manifest.json', 'states.jsonl', 'rollouts.jsonl')},
        'questions': len(items), 'rollouts': len(rows), 'generated_tokens_including_prefix': tokens,
        'statuses': dict(Counter(r['status'] for r in rows)),
        'answer_finish_reasons': dict(Counter(a['finish_reason'] for a in answers)),
        'answer_tokens_mean': sum(len(a['token_ids']) for a in answers)/len(answers) if answers else None,
        'answer_tokens_max': max((len(a['token_ids']) for a in answers), default=0),
        'verify_eligible_questions': sum('VERIFY' in r['eligible'] for r in items),
        'verification_claims': dict(Counter(str(r['verification']['valid']) for r in verification_rows)),
        'all_expected_pairs_present': True, 'seeds_match_declared_derivation': True}
    return manifest, items, rows, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', required=True)
    parser.add_argument('--extension', required=True)
    parser.add_argument('--parent', required=True)
    parser.add_argument('--registry', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    primary, extension, parent = map(Path, (args.primary, args.extension, args.parent))
    registry = json.loads(Path(args.registry).read_text())
    metadata, choices = load_choices(primary, extension/'secondary_choices')
    # The registry is created from metadata only and committed before unblinding.
    for key in ('model_sha256', 'choices_sha256', 'comparison_states_sha256', 'comparison_manifest_sha256'):
        require(registry[key] == metadata[key], f'Pre-unblinding registry mismatch: {key}')
    require(metadata['model_sha256'] == digest(extension/'controller/model.json'), 'Model seal mismatch')
    m1, i1, r1, a1 = audit_collection(primary, 'compare')
    m2, i2, r2, a2 = audit_collection(extension/'collection', 'collect')
    m0, i0, r0, a0 = audit_collection(parent, 'collect')
    require((parent/'states.jsonl').read_bytes() == (extension/'collection/states.jsonl').read_bytes(),
            'Extension changed saved prefixes')
    for name, sha in m2['parent_sha256'].items():
        require(sha == digest(parent/name), f'Extension parent hash mismatch: {name}')
    require(r2[:len(r0)] == r0, 'Extension changed parent outcomes')
    for key in ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype', 'versions'):
        require(m0['model'][key] == m1['model'][key] == m2['model'][key], f'Backend mismatch: {key}')
    for key in ('checkpoints', 'remaining_tokens', 'remaining_budgets', 'step_tokens', 'actions'):
        require(m0['settings'][key] == m1['settings'][key] == m2['settings'][key], f'Intervention mismatch: {key}')
    training_questions = {' '.join(r['state']['question'].split()) for r in i0}
    test_questions = {' '.join(r['state']['question'].split()) for r in i1}
    require(not training_questions & test_questions, 'Train/test question overlap')
    fresh = r2[len(r0):]
    require(len(fresh) == m2['counts']['fresh_rollouts'], 'Fresh rollout count mismatch')
    require(sum(r['cost']['generated_tokens'] for r in fresh) == m2['counts']['fresh_generated_tokens'],
            'Fresh token ledger mismatch')
    require(a2['generated_tokens_including_prefix'] == m2['total_training_generated_tokens'],
            'Training token ledger mismatch')
    report = {'all_checks_passed': True, 'primary': a1, 'extension': a2, 'parent': a0,
              'parent_prefix_bytes_unchanged': True, 'parent_outcomes_unchanged': True,
              'train_test_questions_disjoint': True, 'model_matches_pre_unblinding_seal': True,
              'secondary_action_counts': dict(Counter(r['action'] for r in choices.values())),
              'secondary_model_sha256': metadata['model_sha256'],
              'audit_source_sha256': digest(__file__),
              'note': 'Read-only audit. Raw summaries and raw manifests were not rewritten.'}
    Path(args.output).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
