"""Register and collect compact-action counterfactuals on historical training prefixes."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_gate import SHORT, feasible, run_variant
from voc_baseline.config import load_config
from voc_baseline.data import Problem
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import grade, new_output, read_jsonl
from voc_controller.state import State, eligible


ROOT = Path('research/stochastic_voc/verify-gate-bridge-v1')
ORIGINAL = Path('research/stochastic_voc/budget-online-v1/checkpoints/original70.json')
JOBS = 'verify-gate-bridge-v1'
SEED = 73519
QUESTIONS_PER_STRATUM = 64
QUESTIONS_FILE = 'training128.jsonl'
SOURCE_RUN = Path('research/stochastic_voc/budget-online-v1/run-B4608.json')
IDENTITY = ('model_id', 'resolved_revision', 'chat_template_sha256', 'dtype', 'versions')


def prepare():
    from stochastic_voc.restart_retained import V3, checked_source

    if ROOT.exists():
        raise FileExistsError('Preserve the registered training bridge')
    audit = json.loads((V3 / 'AUDIT.json').read_text())
    original = json.loads(ORIGINAL.read_text())
    identity = {key: original['collection_manifest']['model'][key] for key in IDENTITY[:-1]}
    rows, outcomes = checked_source(V3, audit, identity, 'v3')
    training = [row for row in rows if row['partition'] == 'train']
    ordered = sorted(training, key=lambda row: hashlib.sha256(
        f"{JOBS}|{row['state']['problem_id']}".encode()).digest())
    pools = {has_verify: [r for r in ordered if ('VERIFY' in r['eligible']) == has_verify]
             for has_verify in (True, False)}
    assert all(len(pool) >= QUESTIONS_PER_STRATUM for pool in pools.values())
    weights = {key: len(pool) / QUESTIONS_PER_STRATUM for key, pool in pools.items()}
    selected = sorted([r for pool in pools.values() for r in pool[:QUESTIONS_PER_STRATUM]],
                      key=lambda r: hashlib.sha256(f"order|{JOBS}|{r['state_id']}".encode()).digest())
    assert len(selected) == len({row['state']['problem_id'] for row in selected}) == 2*QUESTIONS_PER_STRATUM
    source_gold = Path('research/stochastic_voc/development-v3/collect320.jsonl')
    problems = {p['id']: p for p in read_jsonl(source_gold)}
    ROOT.mkdir()
    rows_path = ROOT / QUESTIONS_FILE
    with rows_path.open('x') as handle:
        for row in selected:
            example = problems[row['state']['problem_id']]
            assert row['state']['question'] == example['question']
            old_actions = {}
            for a in row['eligible']:
                observed = outcomes[row['state_id'], a]
                assert len(observed) == 4
                old_actions[a] = [dict(correct=r['correct'], tokens=r['cost']['generated_tokens']) for r in observed]
            append(handle, dict(state=row['state'], state_id=row['state_id'], eligible=row['eligible'],
                                sample_weight=weights['VERIFY' in row['eligible']], gold=example['answer'],
                                grader=example['grader'], historical=old_actions))
    run = json.loads(SOURCE_RUN.read_text())
    run.update(name=JOBS, seeds=[SEED])
    run['data']['path'] = rows_path.name
    config = ROOT / 'run.json'
    write(config, run)
    inputs = (rows_path, config, ORIGINAL, Path(__file__).relative_to(Path.cwd()),
              Path('stochastic_voc/verify_gate.py'), Path('voc_controller/actions.py'))
    reg = ROOT / 'REGISTRATION.json'
    write(reg, dict(
        created_utc=datetime.now(timezone.utc).isoformat(), job=JOBS,
        archived_data_source=str(V3), archived_data_audit_sha256=digest(V3 / 'AUDIT.json'),
        archived_gold_source=str(source_gold), archived_gold_sha256=digest(source_gold),
        n_questions=len(selected), questions_file=QUESTIONS_FILE, selection_uses_outcomes=False, seed=SEED,
        population_strata={str(key): len(pool) for key, pool in pools.items()},
        selected_per_stratum=QUESTIONS_PER_STRATUM, sampling='Prefix-only VERIFY eligibility; inverse stratum weights',
        replaced_prelaunch_registration='7d8faaee597a25b5a615c2c10a96152dae649a5444b74887fd05b99ce0d03e81',
        compact_variants={k: list(v) for k, v in SHORT.items()},
        training_only=True, answer_budget=4096, prefix_tokens=256, remaining_tokens=4608,
        model={key: original['collection_manifest']['model'][key] for key in IDENTITY},
        sha256={str(p): digest(p) for p in inputs},
        no_confirmation_outcomes=True))
    print(digest(reg))


def verify_inputs(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError('Registration hash mismatch')
    registration = json.loads(path.read_text())
    for name, expected in registration['sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Registered source changed: {name}')
    return registration


def collect(path, sha, output, deadline):
    from voc_baseline.vllm_backend import VLLMBackend

    registration = verify_inputs(path, sha)
    rows = read_jsonl(path.with_name(registration['questions_file']))
    if (registration['n_questions'] != len(rows)
            or len({row['state']['problem_id'] for row in rows}) != len(rows)
            or registration['compact_variants'] != {k: list(v) for k, v in SHORT.items()}):
        raise ValueError('Registration scope changed')
    check_deadline(deadline)
    config = load_config(path.with_name('run.json'))
    backend = VLLMBackend(config.model, config.sampling)
    if (backend.fixture_only or backend.metadata['prefix_caching'] is not False
            or any(backend.metadata[key] != registration['model'][key] for key in IDENTITY)):
        raise ValueError('Inherited reasoner or inference runtime changed')
    root = new_output(output)
    manifest = dict(status='running', started_utc=utc(), registration_sha256=sha,
                    completed_states=0, completed_forks=0, errors=0,
                    model=backend.metadata, training_only=True, confirmation_generated=False)
    write(root / 'manifest.json', manifest)
    try:
        with (root / 'rollouts.jsonl').open('x') as handle:
            for item in rows:
                check_deadline(deadline)
                state = State.from_dict(item['state'])
                if (state.id != item['state_id'] or state.remaining != 4608
                        or len(state.reasoning) > 256 or eligible(state, 512, 4096) != item['eligible']):
                    raise ValueError('Archived prefix no longer agrees with the registered state')
                problem = Problem(state.problem_id, state.question, item['gold'], item['grader'])
                variants = [v for v in feasible(item['eligible']) if v in SHORT]
                seed = derived_seed(registration['seed'], state.id, JOBS)
                random.Random(seed).shuffle(variants)
                for variant in variants:
                    check_deadline(deadline)
                    row = grade(run_variant(backend, state, variant, seed), problem)
                    append(handle, row)
                    if not row['cost']['complete'] or row['status'] in (
                            'runtime_error', 'unresolved_gold', 'grading_error'):
                        manifest['errors'] += 1
                    manifest['completed_forks'] += 1
                manifest['completed_states'] += 1
                write(root / 'manifest.json', manifest)
                print(json.dumps(dict(event='bridge_state_complete', states=manifest['completed_states'],
                                      forks=manifest['completed_forks'])), flush=True)
        if manifest['errors']:
            raise RuntimeError('Incomplete compact-action outcomes')
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='interrupted', failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = utc()
        write(root / 'manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        collect(args.registration, args.sha256, args.output, args.deadline)
