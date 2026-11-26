"""Confirm additional exact programs and the action-stage cost forecast on fresh MathQA."""

import argparse
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from stochastic_voc import checkpoint_cost_forecast as cost
from stochastic_voc import continuation_gate as gate
from stochastic_voc import mathqa_continuation_development as archive
from stochastic_voc import mathqa_original_phase_cost_analysis as phase
from stochastic_voc import mathqa_program_coverage_development as expanded
from stochastic_voc import mathqa_program_retrieval_confirm as reference
from stochastic_voc import mathqa_program_retrieval_development as program
from stochastic_voc import prepare_roundoff_mathqa as mathqa
from stochastic_voc import roundoff_mathqa_online as prior
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_controller.pipeline import read_jsonl


NAME = 'mathqa-program-expansion-confirm-v1'
ROOT = reference.ROOT.with_name(NAME)
OUTPUT = reference.OUTPUT.with_name(f'stochastic-{NAME}-metal')
COHORT = ROOT/'cohort.jsonl'
REG = ROOT/'REGISTRATION.json'
SCREEN = expanded.ROOT/'DUAL_PANEL_SCREEN.json'
SEEDS = (101771, 101797)
STRATA = ('existing', 'expanded', 'fallback')
SIMILARITY, CONSENSUS, WIDTH = .20, .55, 64


def select():
    assert digest(mathqa.SOURCE) == mathqa.SOURCE_SHA
    with ZipFile(mathqa.SOURCE) as archive_zip:
        test = json.loads(archive_zip.read('test.json'))
        official_other = {' '.join(row['Problem'].casefold().split())
                          for part in ('train.json', 'dev.json')
                          for row in json.loads(archive_zip.read(part))}
    seen_ids = {row['id'] for path in (mathqa.COHORT, reference.COHORT) for row in read_jsonl(path)}
    seen = {mathqa.exposure.signature(test[int(q.rsplit(':', 1)[1])]['Problem']) for q in seen_ids}
    candidates = []
    for i, row in enumerate(test):
        question_id = f'mathqa:test:{i}'
        body = ' '.join(row['Problem'].split())
        group = mathqa.exposure.signature(body)
        if question_id in seen_ids or group in seen or body.casefold() in official_other:
            continue
        opts = mathqa.numeric_options(row['options'])
        answer = row['correct'].strip().lower()
        if opts and answer in opts:
            question = body+' Answer choices are '+', '.join(t for t, _ in opts.values())+'. Give the numerical value.'
            candidates.append((group, dict(id=question_id, question=question, answer=str(opts[answer][1]), grader='numeric_v2')))
    aliases, files = mathqa.corpus_aliases({group for group, _ in candidates}
        | {mathqa.exposure.signature(row['question']) for _, row in candidates})
    candidates.sort(key=lambda item: sha256(f"{NAME}|{item[1]['id']}".encode()).digest())
    remaining = []
    for group, row in candidates:
        if group not in seen and group not in aliases and mathqa.exposure.signature(row['question']) not in aliases:
            remaining.append(row)
            seen.add(group)
    usable = len(remaining) // 8 * 8
    assert usable >= 400
    return remaining[:usable], dict(eligible=len(remaining), included=usable,
        previous_test_questions_excluded=len(seen_ids), examined_local_files=files, pinned_source_sha256=mathqa.SOURCE_SHA)


def route(cohort):
    start = perf_counter()
    original = program.verified_bank()
    extension = expanded.bank(True)
    old_index, new_index = program.retrieval(original), program.retrieval(extension)
    setup = perf_counter()-start
    results, timings = {}, []
    for _ in SEEDS:
        current = {}
        start = perf_counter()
        for row in cohort:
            q = row['question']
            value, similarity, consensus, _ = program.propose(q, original, old_index)
            if reference.accepted(value, similarity, consensus):
                current[row['id']] = ['existing', str(value)]
                continue
            value, similarity, consensus, _ = expanded.ranked_results(q, extension, new_index, True)[-1]
            if value is not None and similarity >= SIMILARITY and consensus >= CONSENSUS:
                current[row['id']] = ['expanded', str(value)]
            else:
                current[row['id']] = ['fallback', None]
        timings.append(perf_counter()-start)
        if results:
            assert results == current
        results = current
    return dict(decisions=results, setup_seconds=setup, routing_seconds=timings,
        original_verified_programs=len(original), expanded_verified_programs=len(extension))


def fit_costs(old):
    ids, actual, frames = phase.extract(prior.REG, (row for _, row in archive.archived(old)))
    assert len(set(ids)) == 400
    keys = sorted(set(ids), key=lambda q: sha256(('fallback-phase-cost|'+q).encode()).digest())
    folds = {q: i%5 for i, q in enumerate(keys)}
    fold = np.asarray([folds[q] for q in ids])
    records = {}
    for name, use in [('query', frames[0]), ('state_and_action', frames[3])]:
        options = []
        for strength in (16., 48., 192., 768.):
            estimates = np.empty(len(actual))
            for k in range(5):
                fit, held = fold != k, fold == k
                estimates[held] = cost.predict(cost.fit(use[fit], actual[fit], strength), use[held])
            options.append((cost.measures(estimates, actual)['wape'], strength))
        error, strength = min(options)
        records[name] = dict(grouped_development_wape=error, model=cost.fit(use, actual, strength))
    return records


def register():
    if ROOT.exists():
        raise FileExistsError(ROOT)
    parent = verify_inputs(reference.REG, digest(reference.REG))
    old = verify_inputs(prior.REG, digest(prior.REG))
    result = json.loads(SCREEN.read_text())
    chosen = result['candidates'][0]
    assert chosen[2] == [True, WIDTH, SIMILARITY, CONSENSUS, 1, 'retain_original_programs']
    assert all(digest(p) == checksum for p, checksum in result['source_sha256'].items())
    cohort, provenance = select()
    models = fit_costs(old)
    decisions = route(cohort)
    ROOT.mkdir()
    COHORT.write_text(''.join(json.dumps(row)+'\n' for row in cohort))
    write(ROOT/'EXPOSURE_AUDIT.json', provenance)
    write(ROOT/'PROGRAM_DECISIONS.json', decisions)
    write(ROOT/'COST_FORECAST.json', models)
    config = json.loads((reference.ROOT/'run.json').read_text())
    config.update(name=NAME, seeds=list(SEEDS))
    config['data']['path'] = COHORT.name
    write(ROOT/'run.json', config)
    controller = ROOT/'controller.json'
    controller.write_bytes((reference.ROOT/controller.name).read_bytes())
    files = {Path(p) for p in parent['sha256']}
    files.update((reference.REG, prior.REG, SCREEN, mathqa.COHORT, Path(expanded.__file__), Path(phase.__file__),
                  Path(__file__), ROOT/'run.json', controller, COHORT, ROOT/'EXPOSURE_AUDIT.json',
                  ROOT/'PROGRAM_DECISIONS.json', ROOT/'COST_FORECAST.json'))
    write(REG, dict(created_utc=utc(), ids=[p['id'] for p in cohort], seeds=list(SEEDS), original=parent['original'],
        prior_policy=reference.REG.as_posix(), safety_threshold_points_per_seed=.1,
        rule='Retain the previously confirmed program action when admitted. On remaining questions, try a wider '
             'library with target-word retrieval and exact options. Otherwise execute unchanged frozen Original70.',
        primary='Paired accuracy by seed and generated tokens across the full independent cohort. Cost is charged '
                'for every observed fallback generation, and CPU setup and routing are available separately. '
                'Group both seeds in a stratified hardware-batch bootstrap.',
        secondary='Compare zero output predictions for program cases and fallback cost models before generation '
                  'and after the original prefix and frozen Q decision. Forecasts do not affect the policy.',
        sha256={str(p):digest(p) for p in sorted(files)}))
    print(json.dumps(dict(registered=utc(), **provenance,
        route_counts={s:sum(a==s for a,_ in decisions['decisions'].values()) for s in STRATA},
        registration_sha256=digest(REG))))


def batches(plan, decisions):
    for stratum in STRATA:
        ids = [key for key in plan['ids'] if decisions[key][0] == stratum]
        for i in range(0, len(ids), 8):
            group = ids[i:i+8]
            for seed in SEEDS:
                yield OUTPUT/f'batches/{stratum}-{i//8:03d}-{seed}.json', stratum, i//8, group, seed


def collect(plan, decision):
    backend, router, bank = gate.backend_for(REG, plan)
    assert set(bank) == set(plan['ids'])
    manifest_path = OUTPUT/'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else dict(started=utc())
    manifest.update(status='running', states=0, errors=0, model=backend.metadata, registration_sha256=digest(REG))
    prior.atomic(manifest_path, manifest)
    try:
        prompt = backend.prepare('What is one plus two?')
        backend.generate_many([(prompt, 24, 101807+i, True) for i in range(8)])
        for path, stratum, group, ids, seed in batches(plan, decision):
            if path.exists():
                record = json.loads(path.read_text())
                assert record['registration_sha256'] == digest(REG) and record['ids'] == ids and record['seed'] == seed
            else:
                start = perf_counter()
                rows = short.original(backend, router, [(bank[q], seed) for q in ids])
                wall = perf_counter()-start
                prior.atomic(path, dict(stratum=stratum, group=group, ids=ids, seed=seed, rows=rows, wall=wall,
                    registration_sha256=digest(REG)))
            manifest['states'] += len(ids)
            prior.atomic(manifest_path, manifest)
            print(json.dumps(dict(states=manifest['states'], total=2*len(plan['ids']), stratum=stratum)), flush=True)
        manifest.update(status='complete')
        manifest.pop('error', None)
    except BaseException as error:
        manifest.update(status='interrupted', errors=1, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        manifest['last_change'] = utc()
        prior.atomic(manifest_path, manifest)


def audit(plan, decisions, ledger):
    manifest = json.loads((OUTPUT/'manifest.json').read_text())
    count = len(plan['ids'])
    assert manifest['status'] == 'complete' and manifest['states'] == 2*count
    truth = {r['id']:Fraction(r['answer']) for r in read_jsonl(COHORT)}
    stratum_rows = {s:{} for s in STRATA}
    raw_fallback = []
    seed_hits = {seed:np.zeros(2, dtype=int) for seed in SEEDS}
    for path, stratum, group, ids, seed in batches(plan, decisions):
        record = json.loads(path.read_text())
        assert (record['ids'], record['seed'], record['registration_sha256']) == (ids,seed,digest(REG))
        rows = record['rows']
        assert [r['problem_id'] for r in rows] == ids and all(r['seed'] == seed for r in rows)
        assert all(sum(r['ledger'].values()) == r['output_tokens'] for r in rows)
        original = sum(bool(r['correct']) for r in rows)
        output = sum(r['output_tokens'] for r in rows)
        fallback = stratum == 'fallback'
        hit = original if fallback else sum(Fraction(decisions[q][1]) == truth[q] for q in ids)
        seed_hits[seed] += [original, hit]
        if fallback:
            raw_fallback.extend(rows)
        group_totals = stratum_rows[stratum].setdefault(group, np.zeros(7))
        group_totals += [len(ids), original, hit, output, output*fallback, record['wall'], record['wall']*fallback]
    by_stratum = {name:np.asarray(list(values.values())) for name,values in stratum_rows.items() if values}
    totals = {name:values.sum(axis=0) for name,values in by_stratum.items()}
    states, original, updated, output, reduced, full_wall, fallback_wall = sum(totals.values())
    assert states == 2*count
    rng = np.random.default_rng(61409)
    boot = sum(part[rng.integers(len(part),size=(20000,len(part)))].sum(axis=1) for part in by_stratum.values())
    models = json.loads((ROOT/'COST_FORECAST.json').read_text())
    _, targets, features = phase.extract(REG, raw_fallback)
    predictions = {name:cost.predict(models[name]['model'], features[j]) for name,j in [('query',0),('state_and_action',3)]}
    accuracy_ci = np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975])
    saving_ci = np.quantile(1-boot[:,4]/boot[:,3],[.025,.975])
    lookup = sum(ledger['routing_seconds'])
    result = dict(questions=count, states=int(states), seeds=list(SEEDS), original_accuracy=original/states,
        hybrid_accuracy=updated/states, accuracy_delta=(updated-original)/states, accuracy_ci95=accuracy_ci.tolist(),
        separate_seed_accuracy_deltas=[float((v[1]-v[0])/count) for v in seed_hits.values()],
        original_tokens=output/states, hybrid_tokens=reduced/states, token_saving=1-reduced/output,
        token_ci95=saving_ci.tolist(), original_wall_seconds=full_wall, fallback_wall_seconds=fallback_wall,
        setup_seconds=ledger['setup_seconds'], routing_seconds=lookup,
        partitioned_wall_saving=1-(fallback_wall+lookup)/full_wall,
        strata={name:dict(states=int(v[0]),correct_original=int(v[1]),correct_hybrid=int(v[2]),
            original_tokens=int(v[3]),hybrid_tokens=int(v[4])) for name,v in totals.items()},
        forecast={name:cost.measures(values,targets) for name, values in predictions.items()},
        forecast_scope='Fallback cases only; other paths have exact zero generated output.',
        model=manifest['model'], registration_sha256=digest(REG))
    prior.atomic(OUTPUT/'AUDIT.json', result)
    print(json.dumps(result,indent=2))


def run():
    plan = verify_inputs(REG, digest(REG))
    ledger = json.loads((ROOT/'PROGRAM_DECISIONS.json').read_text())
    decisions = ledger['decisions']
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUTPUT/'AUDIT.json').exists():
            collect(plan, decisions)
        audit(plan, decisions, ledger)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('mode', choices=('register','run'))
    {'register':register,'run':run}[cli.parse_args().mode]()
