"""Measure fully charged 64-token exits on the 47 author-training controls."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind, register
from fit_range_original_pairs import SEEDS, terminal
from fit_science_prefix_purchase import oracle
from measure_capped_original_tail import source
from measure_native_budget_split import CUE
from measure_prefix_calculation import study_dir
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation


def measure(backend, scorer, q, control):
    state = control['original_state']
    kept = state['reasoning'][:64]
    finish = state['finish_reason'] if kept == state['reasoning'] else 'length'
    cue = backend.encode(CUE)
    values = options(q['question'])
    suffixes = [backend.encode(v + '}') for v in values]
    prompt = state['prompt']
    context = prompt + kept + backend.finalization_suffix(Generation([], '', finish, 0)) + cue
    scored = readout(backend, scorer, context, suffixes, values)
    prior = np.array(scorer(backend, cue, suffixes))
    scores = np.array(scored['scores']) - 0.5 * prior
    choice = int(scores.argmax())
    gen = len(kept) + len(suffixes[choice])
    submitted = len(prompt) + scored['submitted'] + len(cue) + len(values) * (max(map(len, suffixes)) - 1)
    answer = r'\boxed{' + values[choice] + '}'
    return dict(early=[int(grade_answer(answer, q['answer'], q['grader']).correct), gen, gen + submitted],
                original=terminal(q, control), scores=scored['scores'], prior=prior.tolist(),
                choice=choice, actual_prefix=len(kept))


def run(root):
    bank, refs = source(root)
    out = study_dir(root) / 'mixed-budget/extra-source/expression-adapter/science-prefix/author64'
    out.mkdir(exist_ok=True)
    reg = register(out/'REGISTRATION.json', dict(code=hash_file(Path(__file__)), cap=64,
        inputs={k:v[1] for k,v in refs.items()}, seeds=SEEDS, weight=0.5,
        scope='Measure all 47 available training control questions, two seeds, no selection or formal test. '
        'Use original native prefix, same half-neutral numeric readout, bill early action in full even when original is repurchased. '
        'Evaluate a label-aware upper bound on routing, one fallback subset shared across seeds, no individual oracle IDs exported. '
        'These are sampled source controls; sums describe the 47, without extrapolating to their parent pool.'))
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _, _, plan, _ = bind(root)
    backend, _, _ = v60.gate.backend_for(REG, plan)
    scorer = scorer_for(backend)
    rows = {}
    hashes = {}
    for name, (path, digest, field) in sorted(refs.items()):
        raw = checked_batch(path, digest)
        controls = (raw['arms']['original'] if field == 'arms' else raw['arm'])['rows']
        dest = out/name
        if not dest.exists():
            results = {c['problem_id']:measure(backend, scorer, bank[c['problem_id']], c) for c in controls}
            atomic(dest, dict(registration=reg, seed=controls[0]['seed'], rows=results))
        batch = read(dest)
        assert batch['registration'] == reg and set(batch['rows']) == {c['problem_id'] for c in controls}
        for c in controls:
            key = (c['problem_id'], c['seed'])
            assert key not in rows and c['seed'] == batch['seed']
            rows[key] = batch['rows'][key[0]]
        hashes[name] = hash_file(dest)
    ids = sorted({k for k,s in rows})
    assert len(ids) == 47 and len(rows) == 2*len(ids)
    early, original = [np.array([[rows[k,s][a] for k in ids] for s in SEEDS]) for a in ('early','original')]
    result = dict(registration=reg, receipts=hashes, seeds=SEEDS, questions=len(ids),
                  early=early.sum(axis=1).tolist(), original=original.sum(axis=1).tolist(), oracle=oracle(early, original))
    atomic(out/'AUDIT.json', result)
    print(result['early'], result['original'], result['oracle'])


if __name__ == '__main__':
    root = Path(sys.argv[1]).resolve()
    with (root/'short-option-rotation-development/worker.lock').open('a') as worker:
        fcntl.flock(worker, fcntl.LOCK_EX)
        run(root)
