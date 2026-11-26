"""Run paired Original70, bounded, and repaired policies on the reserved transfer set."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from stochastic_voc import mathqa_early_eos_rescue_probe as development
from stochastic_voc import mmlupro_numeric_control_online as base
from stochastic_voc import mmlupro_repaired_finalization as repaired
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings


ROOT = base.ROOT.with_name('mmlupro-numeric-cross-subject-v1')
OUTPUT = base.OUTPUT.with_name('stochastic-mmlupro-numeric-cross-subject-v1-metal')
REG = ROOT / 'REGISTRATION.json'
EXPOSURE = ROOT / 'EXPOSURE_AUDIT.json'
SEEDS = 102529, 102533
ARMS = 'original70', 'bounded', 'repaired'
BATCH = 8
read = base.read
atomic = base.atomic


def register(policy):
    if REG.exists() or OUTPUT.exists():
        raise FileExistsError(REG)
    original = verify_inputs(base.REG, digest(base.REG))['original']
    exposure = read(EXPOSURE)
    cohort = ROOT / f'cohort{exposure["questions"]}.jsonl'
    assert digest(cohort) == exposure['cohort_sha256']
    ids = [row['id'] for row in read_jsonl(cohort)]
    assert len(ids) == exposure['questions'] == len(set(ids))
    assert set(ids).isdisjoint(read(base.REG)['ids']) and set(SEEDS).isdisjoint(base.SEEDS)
    proof = development.OUT / 'AUDIT.json'
    assert read(proof)['registration_sha256'] == digest(development.REG)
    run_file, controller = ROOT / 'run.json', ROOT / 'controller.json'
    config = read(base.ROOT / 'run.json')
    config.update(name=ROOT.name, seeds=SEEDS)
    config['data']['path'] = cohort.name
    write(run_file, config)
    controller.write_bytes((base.ROOT / 'controller.json').read_bytes())
    cue = repaired.cue_gate.OUT if policy == 'cue-and-direct-restart' else None
    sources = [Path(__file__), Path(base.__file__), Path(repaired.__file__), base.REG, cohort, EXPOSURE,
               run_file, controller, proof, development.REG, development.OUT / 'POLICY_REPLAY.json']
    if cue:
        assert verify_inputs(cue, digest(cue))['original_q'] == original
        sources += [cue, Path(repaired.cue_gate.__file__)]
    write(REG, dict(created=utc(), ids=ids, seeds=SEEDS, original=original, policy=policy,
        arms=ARMS, cue_artifact=str(cue) if cue else None, output_cap=base.CAP,
        design='Run three complete policies in random order on each group with identical prompts, '
               'seeds, Q values and sampled reasoner. Compare Original70, the bounded cascade, and '
               'the registered repair variant. Restart directly after invalid natural EOS and keep '
               'VERIFY with conditional RESTART at the cap. '
               'Count all native and rescue requests directly at the backend. Independent paired '
               'intervals resample whole question groups with both original seeds.',
        sha256={str(path): digest(path) for path in sources}))
    print(dict(questions=len(ids), states=len(ids) * len(SEEDS), policy=policy, registration=digest(REG)))


def groups(plan):
    for start in range(0, len(plan['ids']), BATCH):
        ids = plan['ids'][start:start + BATCH]
        for seed in plan['seeds']:
            yield OUTPUT / 'batches' / f'{start // BATCH:03d}-{seed}.json', ids, seed


def evaluate_arm(name, backend, router, pairs, cue):
    meter = repaired.RequestLedger(backend)
    start = perf_counter()
    if name == 'original70':
        rows = base.short.original(meter, router, pairs)
    elif name == 'bounded':
        rows = base.candidate(meter, router, pairs)
    else:
        rows = repaired.run(meter, router, pairs, frozen_cue=cue)
    elapsed = perf_counter() - start
    assert meter.generated == sum(row['output_tokens'] for row in rows)
    return dict(rows=rows, wall=elapsed, submitted=meter.submitted, generated=meter.generated, calls=meter.calls)


def collect(plan):
    backend, router, bank = base.parent.prior.factory.backend_for(REG, plan)
    assert set(bank) == set(plan['ids'])
    artifact = plan['cue_artifact']
    cue = verify_inputs(Path(artifact), plan['sha256'][artifact]) if artifact else None
    manifest = OUTPUT / 'manifest.json'
    stamp = read(manifest) if manifest.exists() else dict(started=utc())
    lock = digest(REG)
    assert stamp.get('registration', lock) == lock
    stamp.update(status='running', states=0, target=len(bank) * len(SEEDS), errors=0,
                 registration=lock, model=backend.metadata, policy=plan['policy'])
    atomic(manifest, stamp)
    try:
        prompts = [(backend.prepare('What is seven plus nine?'), 24, 102541 + i, True) for i in range(BATCH)]
        backend.generate_many(prompts)
        for path, ids, seed in groups(plan):
            if not path.exists():
                pairs = [(bank[q], seed) for q in ids]
                order = list(ARMS)
                random.Random(derived_seed(seed, ','.join(ids), ROOT.name)).shuffle(order)
                arms = {name: evaluate_arm(name, backend, router, pairs, cue) for name in order}
                atomic(path, dict(ids=ids, seed=seed, order=order, arms=arms, registration=lock))
            recorded = read(path)
            assert recorded['ids'] == ids and recorded['seed'] == seed and recorded['registration'] == lock
            stamp['states'] += len(ids)
            atomic(manifest, stamp)
            print(dict(states=stamp['states'], target=stamp['target']), flush=True)
        stamp['status'] = 'complete'
        stamp.pop('error', None)
    except BaseException as exc:
        stamp.update(status='interrupted', errors=1, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stamp['updated'] = utc()
        atomic(manifest, stamp)


def audit(plan):
    cfg, _ = settings(ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(cfg.data)[0]}
    n = len(bank)
    values = np.zeros(((n + BATCH - 1) // BATCH, len(SEEDS), len(ARMS), 5))
    groups_sizes = np.zeros(len(values), dtype=int)
    receipts, route = {}, Counter()
    lock = digest(REG)
    for i, (path, ids, seed) in enumerate(groups(plan)):
        saved = read(path)
        assert saved['ids'] == ids and saved['seed'] == seed and saved['registration'] == lock
        receipts[str(path)] = digest(path)
        k, j = divmod(i, len(SEEDS))
        groups_sizes[k] = len(ids)
        for m, label in enumerate(ARMS):
            record = saved['arms'][label]
            rows = record['rows']
            grades = []
            for q, row in zip(ids, rows, strict=True):
                assert q == row['problem_id'] and seed == row['seed']
                grades.append(base.parent.regrade(row, bank[q]))
                if label == 'repaired':
                    route[row['route']] += 1
                    route['cue'] += int(row.get('used_equation_cue', False))
                    route['repaired_invalid_eos'] += int(row.get('rescue_at') == 'invalid_eos')
            correct, generated = np.sum(grades, axis=0)
            assert generated == record['generated']
            values[k, j, m] = [correct, generated, record['submitted'], record['wall'], record['calls']]
    assert groups_sizes.sum() == n
    summed = values.sum(axis=1)
    average = summed.sum(axis=0) / (n * len(SEEDS))
    choice = np.random.default_rng(102547).integers(len(summed), size=(20_000, len(summed)))
    sampled = summed[choice].sum(axis=1) / (len(SEEDS) * groups_sizes[choice].sum(axis=1))[:, None, None]
    metrics = ('accuracy', 'generated_tokens', 'submitted_tokens', 'seconds', 'calls')
    differences = {}
    for before, after in ((0, 1), (0, 2), (1, 2)):
        a, b = average[before], average[after]
        x, y = sampled[:, before], sampled[:, after]
        deviations = np.column_stack([y[:, 0] - x[:, 0], 1 - y[:, 1] / x[:, 1],
            1 - (y[:, 1] + y[:, 2]) / (x[:, 1] + x[:, 2]), 1 - y[:, 3] / x[:, 3]])
        seed_delta = (values[:, :, after, 0] - values[:, :, before, 0]).sum(axis=0) / n
        differences[f'{ARMS[after]}_vs_{ARMS[before]}'] = dict(accuracy_delta=b[0] - a[0],
            seed_accuracy_delta=seed_delta.tolist(),
            generated_saving=1 - b[1] / a[1], total_saving=1 - (b[1] + b[2]) / (a[1] + a[2]),
            time_saving=1 - b[3] / a[3],
            ci95=dict(zip(('accuracy_delta', 'generated_saving', 'total_saving', 'time_saving'),
                           np.quantile(deviations, [.025, .975], axis=0).T.tolist(), strict=True)))
    result = dict(created=utc(), questions=n, regraded_outputs=len(ARMS) * n * len(SEEDS),
        metrics={key: dict(zip(metrics, row.tolist(), strict=True)) for key, row in zip(ARMS, average, strict=True)},
        contrasts=differences, repaired_routes=route, batches=receipts, registration_sha256=lock)
    atomic(OUTPUT / 'AUDIT.json', result)
    print({key: value for key, value in result.items() if key != 'batches'})


def run():
    plan = verify_inputs(REG, digest(REG))
    (OUTPUT / 'batches').mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = OUTPUT / 'manifest.json'
        if not manifest.exists() or read(manifest)['status'] != 'complete':
            collect(plan)
        audit(plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run'))
    parser.add_argument('--policy', choices=('direct-restart', 'cue-and-direct-restart'))
    args = parser.parse_args()
    if args.mode == 'register':
        if not args.policy:
            parser.error('registration requires --policy')
        register(args.policy)
    else:
        run()
