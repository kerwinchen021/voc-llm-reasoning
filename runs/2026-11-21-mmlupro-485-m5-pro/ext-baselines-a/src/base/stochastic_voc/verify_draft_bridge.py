"""Collect the complete-draft action branches on the existing training slate."""

import argparse
import json
from pathlib import Path

from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.online import append
from stochastic_voc.verify_draft import CAPS, make_request, output as generation_output
from stochastic_voc.verify_gate_bridge import IDENTITY, ORIGINAL, ROOT as PREVIOUS, SOURCE_RUN, verify_inputs
from voc_baseline.config import load_config
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import new_output, read_jsonl


JOB = 'verify-draft-bridge-v2'
ROOT = Path('research/stochastic_voc') / JOB
DESIGN = Path('research/stochastic_voc/VERIFY_DRAFT_DESIGN.md')
SEED = 74959
BATCH = 12


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    frozen = PREVIOUS / 'REGISTRATION.json'
    old = verify_inputs(frozen, digest(frozen))
    source = PREVIOUS / old['questions_file']
    ROOT.mkdir()
    config = ROOT / 'run.json'
    run = json.loads(SOURCE_RUN.read_text())
    run.update(name=JOB, seeds=[SEED])
    write(config, run)
    inputs = (source, config, DESIGN, ORIGINAL,
        *(Path('stochastic_voc') / f'{m}.py' for m in
          ('verify_gate', 'verify_gate_bridge', 'verify_draft', 'verify_draft_bridge')))
    reg = ROOT / 'REGISTRATION.json'
    write(reg, dict(job=JOB, created_utc=utc(), model=old['model'], source=str(source),
        previous_registration=digest(frozen), questions=old['n_questions'], batch=BATCH,
        seed=SEED, caps=CAPS, sha256={str(p): digest(p) for p in inputs},
        training_only=True, confirmation_generated=False))
    print(digest(reg))


def collect(path, sha, output, deadline):
    from voc_baseline.vllm_backend import VLLMBackend

    plan = verify_inputs(path, sha)
    rows = read_jsonl(plan['source'])
    assert len(rows) == plan['questions'] and plan['caps'] == CAPS and plan['batch'] == BATCH
    assert len({r['state']['problem_id'] for r in rows}) == len(rows)
    check_deadline(deadline)
    config = load_config(path.with_name('run.json'))
    backend = VLLMBackend(config.model, config.sampling)
    if backend.fixture_only or any(backend.metadata[k] != plan['model'][k] for k in IDENTITY):
        raise ValueError('Original model or runtime changed')
    root = new_output(output)
    manifest = dict(status='running', model=backend.metadata, training_only=True, registration_sha256=sha,
                    started_utc=utc(), completed_states=0, completed_forks=0, errors=0,
                    confirmation_generated=False)
    write(root/'manifest.json', manifest)
    try:
        with (root/'rollouts.jsonl').open('x') as handle:
            for start in range(0, len(rows), BATCH):
                batch = rows[start:start+BATCH]
                seeds = [derived_seed(plan['seed'], r['state_id'], JOB) for r in batch]
                collected = {r['state_id']: {} for r in batch}
                for branch in CAPS:
                    check_deadline(deadline)
                    requests = [
                        make_request(backend, r['state']['question'], branch, seed, collected[r['state_id']].get('DRAFT'))
                        for r, seed in zip(batch, seeds, strict=True)]
                    generations = backend.generate_many(requests)
                    for row, request, generation in zip(batch, requests, generations, strict=True):
                        record = generation_output(request, generation)
                        grade = grade_answer(record['text'], row['gold'], row['grader'])
                        record.update(correct=grade.correct, grading_status=grade.status)
                        collected[row['state_id']][branch] = record
                for row, seed in zip(batch, seeds, strict=True):
                    append(handle, dict(state_id=row['state_id'], seed=seed, branches=collected[row['state_id']]))
                manifest['completed_states'] += len(batch)
                manifest['completed_forks'] += len(batch)*len(CAPS)
                write(root/'manifest.json', manifest)
                print(json.dumps(dict(event='draft_batch_complete', states=manifest['completed_states'],
                                      forks=manifest['completed_forks'])), flush=True)
        manifest['status'] = 'complete'
    except BaseException as exc:
        manifest.update(status='interrupted', errors=1, failure=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['finished_utc'] = utc()
        write(root/'manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    parser.add_argument('--registration', type=Path)
    parser.add_argument('--sha256')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--deadline', type=float)
    args = parser.parse_args()
    if args.register:
        register()
    else:
        collect(args.registration, args.sha256, args.output, args.deadline)
