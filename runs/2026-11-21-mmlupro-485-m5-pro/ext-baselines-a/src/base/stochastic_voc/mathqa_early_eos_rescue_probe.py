"""Measure VERIFY after an invalid early EOS on paid finalization states."""

import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from stochastic_voc import mathqa_finalization_cue_development as cue
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import settings
from voc_controller.state import verification


REG = cue.REG.with_name('EARLY_EOS_RESCUE_ADDENDUM.json')
OUT = cue.OUT.with_name('stochastic-mathqa-early-eos-rescue-v1-metal')
REPEATS = (102281, 102287)
LATE = cue.source.screen.late
SHORT = cue.source.prior.short


def observations():
    plan, parent = cue.records()
    paired = cue.read(cue.OUT / 'PAIRED_AUDIT.json')
    config, _ = settings(cue.source.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(config.data)[0]}
    paths = {}
    for name, checksum in paired['batch_hashes'].items():
        path = Path(name)
        assert digest(path) == checksum
        b = cue.read(path)
        for i, (q, seed) in enumerate(b['cases']):
            for arm in cue.SUFFIXES:
                actual = b['arms'][arm]
                answer = actual['answers'][i]
                legal = LATE.usable_option(bank[q], SHORT.complete_box(answer['text']))
                if answer['finish_reason'] == 'eos' and legal is None:
                    assert actual['terminal'][i]['verify'] is None
                    paths[arm, q, seed] = parent[q, seed], answer, actual['terminal'][i], bank[q]
    return plan, paths


def register():
    if REG.exists():
        raise FileExistsError(REG)
    _, paths = observations()
    files = (Path(__file__), cue.REG, cue.OUT / 'PAIRED_AUDIT.json',
             cue.OUT / 'FINAL_ANSWER_DIAGNOSTIC.json', cue.TOKENIZER)
    write(REG, dict(created=utc(), repeats=REPEATS, cases=list(paths),
        design='Use stored final answers ending naturally without a complete legal numeric box. '
               'Remove the terminal EOS token and apply the existing bounded VERIFY step. '
               'Use RESTART if VERIFY returns no legal option. Run twice with new paired seeds. '
               'Report accuracy and added cost after the paid prefix and finalization.',
        sha256={str(p): digest(p) for p in files}))
    print(dict(states=len(paths), expected_verify_calls=2 * len(paths), registration_sha256=digest(REG)))


def collect(frozen, plan, paths):
    backend, _, _ = cue.source.prior.factory.backend_for(cue.source.REG, plan)
    for arm in cue.SUFFIXES:
        increment = backend.encode(cue.SUFFIXES[arm]) if cue.SUFFIXES[arm] else []
        keys = [key for key in frozen['cases'] if key[0] == arm]
        for offset in range(0, len(keys), 8):
            path = OUT / f'{arm}-{offset // 8:03d}.json'
            cases = keys[offset:offset + 8]
            if path.exists():
                b = cue.read(path)
                assert b['cases'] == cases and b['registration_sha256'] == digest(REG)
                continue
            options = []
            for key in cases:
                _, q, seed = key
                old, answer, _, problem = paths[tuple(key)]
                tokens = answer['token_ids']
                assert tokens[-1] in backend.eos_ids
                state = old['original_state']
                prefix = state['prompt'] + state['reasoning'] + old['raw']['finalization_token_ids']
                prefix += increment + tokens[:-1]
                options.append((q, seed, problem, dict(prefix=prefix, check=verification(answer['text']))))
            trials = {}
            for repeat in frozen['repeats']:
                start = perf_counter()
                jobs = [(dict(seed=derived_seed(repeat, q, f'cue-early-eos-{s}')), p, detail)
                        for q, s, p, detail in options]
                verify = LATE.pursue(backend, jobs, 'verify')
                retry_indices = [i for i, v in enumerate(verify) if v['accepted'] is None]
                restart = {i: v for i, v in zip(retry_indices,
                    LATE.pursue(backend, [jobs[i] for i in retry_indices], 'restart') if retry_indices else [],
                    strict=True)}
                trials[repeat] = dict(verify=verify, restart=restart, seconds=perf_counter() - start)
            cue.earlier.dev.late.old.atomic(path, dict(cases=cases, trials=trials, registration_sha256=digest(REG)))
            print(dict(arm=arm, saved=offset + len(cases), target=len(keys)), flush=True)


def audit(frozen, paths):
    tokenizer = Tokenizer.from_file(str(cue.TOKENIZER))
    results, hashes = defaultdict(list), {}
    seconds = defaultdict(float)
    for path in sorted(OUT.glob('*.json')):
        if path.name == 'AUDIT.json':
            continue
        b = cue.read(path)
        assert b['registration_sha256'] == digest(REG)
        hashes[str(path)] = digest(path)
        for trial in b['trials'].values():
            for i, key in enumerate(b['cases']):
                arm, q, seed = key
                _, _, earlier, problem = paths[arm, q, seed]
                paid = 0
                output = None
                for result in (trial['verify'][i], trial['restart'].get(str(i))):
                    if result:
                        ids = result['answer']['token_ids']
                        text = LATE.LEADING + tokenizer.decode(ids, skip_special_tokens=True)
                        output = LATE.usable_option(problem, SHORT.complete_box(text))
                        assert output == result['accepted'] and result['tokens'] == result['prefix_tokens'] + len(ids)
                        paid += result['tokens']
                hit = SHORT.score(problem, output or '')
                results[arm].append((q, seed, int(hit) - int(earlier['grade']), paid))
            seconds[b['cases'][0][0]] += trial['seconds']
    assert sum(map(len, results.values())) == len(paths) * len(REPEATS)
    summary = {}
    for arm, rows in results.items():
        deltas = np.asarray([r[2:] for r in rows])
        seed_deltas = {str(s): int(sum(hit for _, j, hit, _ in rows if s == j)) for s in {r[1] for r in rows}}
        summary[arm] = dict(states=len(rows) // len(REPEATS), repeated_draws=len(rows),
            accuracy_delta=float(deltas[:, 0].mean()), correct_gain_on_repeated_draws=int(deltas[:, 0].sum()),
            net_correct_by_checkpoint_seed=seed_deltas, added_generated_per_state=float(deltas[:, 1].mean()),
            measured_rescue_seconds=seconds[arm])
    write(OUT / 'AUDIT.json', dict(created=utc(), results=summary, registration_sha256=digest(REG), batch_hashes=hashes))
    print(summary)


def run():
    frozen = verify_inputs(REG, digest(REG))
    plan, paths = observations()
    assert set(map(tuple, frozen['cases'])) == set(paths)
    OUT.mkdir(exist_ok=True)
    with (OUT / 'worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(frozen, plan, paths)
        audit(frozen, paths)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run'))
    {'register': register, 'run': run}[parser.parse_args().mode]()
