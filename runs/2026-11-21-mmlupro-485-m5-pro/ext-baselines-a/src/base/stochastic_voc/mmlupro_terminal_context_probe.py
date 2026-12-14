"""Measure shorter VERIFY context and direct RESTART from paid capped states."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from stochastic_voc import mmlupro_numeric_control_online as source
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.mathqa_finalization_cost_forecast import TOKENIZER
from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import Generation, derived_seed
from voc_controller.pipeline import settings
from voc_controller.state import verification


REG = source.ROOT / 'TERMINAL_CONTEXT_ADDENDUM.json'
OUT = source.OUTPUT.with_name('stochastic-mmlupro-terminal-context-v1-metal')
REPEATS = 102571, 102587
ARMS = 'full_verify', 'tail_verify', 'direct_restart'
TAIL = 160
read = source.read


def paths():
    plan = verify_inputs(source.REG, digest(source.REG))
    audit = read(source.OUTPUT / 'AUDIT.json')
    assert audit['registration_sha256'] == digest(source.REG)
    cfg, _ = settings(source.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(cfg.data)[0]}
    selected = {}
    for file, ids, seed in source.batches(plan):
        assert digest(file) == audit['batch_hashes'][str(file)]
        saved = read(file)['arms']['candidate']['rows']
        for q, row in zip(ids, saved, strict=True):
            assert row['problem_id'] == q and row['seed'] == seed
            answer = row['raw']['answer']
            if answer and answer['finish_reason'] == 'length' and len(answer['token_ids']) == source.CAP:
                problem = bank[q]
                if source.choice(problem, source.short.complete_box(answer['text'])) is None:
                    assert 'late_intervention' in row
                    selected[q, seed] = row, problem
    return plan, selected


def register():
    if REG.exists():
        raise FileExistsError(REG)
    _, selected = paths()
    assert len(selected) == 368
    files = (Path(__file__), source.REG, source.OUTPUT / 'AUDIT.json', TOKENIZER,
             Path(source.__file__), Path(source.LATE.__file__))
    write(REG, dict(created=utc(), contexts=[list(k) for k in selected], repeats=REPEATS, arms=ARMS,
        tail_tokens=TAIL, source_questions=len({q for q, _ in selected}),
        design='On every earlier capped finalization without a complete legal choice, compare the exact '
               'full prefix, the original query with a closed reasoning section and the last 160 answer '
               'tokens, and a scratch RESTART. Both VERIFY variants use the same arithmetic evidence and '
               'conditionally restart after invalid output. Run two fresh paired draws from each state, '
               'randomize procedure order, and meter all physically submitted and generated tokens. '
               'Report marginal measured resource use and regrade the three terminal responses. The '
               'original 600 questions are development evidence for choosing a future policy.',
        sha256={str(p): digest(p) for p in files}))
    print(dict(states=len(selected), questions=len({q for q, _ in selected}), registration=digest(REG)))


def execute(backend, selected, cases, repeat, arm):
    meter = RequestLedger(backend)
    start = perf_counter()
    tuples = []
    closed = backend.finalization_suffix(Generation([], '', 'length', 0.)) if arm == 'tail_verify' else []
    for q, seed in cases:
        row, problem = selected[q, seed]
        raw, state = row['raw'], row['original_state']
        answer = raw['answer']
        if arm == 'full_verify':
            prefix = (list(state['prompt'] + state['reasoning']) if raw['action'] == 'STOP' else
                      raw['intervention_prefix_token_ids'])
            prefix = prefix + raw['finalization_token_ids'] + answer['token_ids']
        elif arm == 'tail_verify':
            prefix = list(state['prompt']) + closed + answer['token_ids'][-TAIL:]
        else:
            prefix = []
        branch = {'seed': derived_seed(repeat, q, f'mmlupro-terminal-context|{seed}')}
        tuples.append((branch, problem, prefix, verification(answer['text'])))
    if arm == 'direct_restart':
        first, follow = [], dict(enumerate(source.rescue(meter, tuples, restart=True)))
    else:
        first = source.rescue(meter, tuples)
        need = [i for i, result in enumerate(first) if result['accepted'] is None]
        results = source.rescue(meter, [tuples[i] for i in need], restart=True)
        follow = dict(zip(need, results, strict=True))
    elapsed = perf_counter() - start
    assert meter.generated == sum(r['tokens'] for r in [*first, *follow.values()])
    return dict(verify=first, restart=follow, seconds=elapsed, submitted=meter.submitted,
                generated=meter.generated, calls=meter.calls)


def groups(frozen):
    for offset in range(0, len(frozen['contexts']), 8):
        keys = frozen['contexts'][offset:offset + 8]
        for repeat in frozen['repeats']:
            yield OUT / f'{offset // 8:03d}-{repeat}.json', keys, repeat


def collect(frozen, plan, selected):
    backend, _, _ = source.parent.prior.factory.backend_for(source.REG, plan)
    stamp = OUT / 'manifest.json'
    target = len(selected) * len(REPEATS)
    m = dict(status='running', states=0, target=target, errors=0, registration=digest(REG))
    source.atomic(stamp, m)
    try:
        for file, cases, repeat in groups(frozen):
            if not file.exists():
                order = list(ARMS)
                random.Random(derived_seed(repeat, file.stem, OUT.name)).shuffle(order)
                data = {a: execute(backend, selected, cases, repeat, a) for a in order}
                source.atomic(file, dict(keys=cases, repeat=repeat, order=order, results=data, registration=digest(REG)))
            previous = read(file)
            assert previous['registration'] == digest(REG) and previous['keys'] == cases and previous['repeat'] == repeat
            m['states'] += len(cases)
            source.atomic(stamp, m)
            print(dict(states=m['states'], target=target), flush=True)
        m['status'] = 'complete'
    except BaseException as exc:
        m.update(status='interrupted', errors=1, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        m['updated'] = utc()
        source.atomic(stamp, m)


def audit(frozen, selected):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    proof, bills = {}, {arm: Counter() for arm in ARMS}
    observations = {arm: {} for arm in ARMS}
    for file, cases, repeat in groups(frozen):
        block = read(file)
        assert block['registration'] == digest(REG) and block['keys'] == cases and block['repeat'] == repeat
        proof[str(file)] = digest(file)
        for arm in ARMS:
            b, ledger = block['results'][arm], bills[arm]
            ledger.update(drawn=len(cases), submitted=b['submitted'], generated=b['generated'], seconds=b['seconds'],
                          calls=b['calls'], verify_calls=len(b['verify']), restart_cases=len(b['restart']))
            generated = 0
            for i, (q, seed) in enumerate(cases):
                problem = selected[q, seed][1]
                first = b['verify'][i] if b['verify'] else None
                second = b['restart'].get(str(i))
                assert (second is not None) == (first is None or first['accepted'] is None)
                for branch in (first, second):
                    if branch is None:
                        continue
                    ids = branch['answer']['token_ids']
                    box = source.short.complete_box(source.LATE.LEADING + tokenizer.decode(ids, skip_special_tokens=True))
                    accepted = source.choice(problem, box)
                    assert accepted == branch['accepted'] and branch['tokens'] == len(ids) + branch['prefix_tokens']
                    assert branch['correct'] == source.short.score(problem, accepted or '')
                    generated += branch['tokens']
                hit = int((second or first)['correct'])
                observations[arm][q, seed, repeat] = hit
                ledger.update(correct=hit, verify_correct=int(bool(first and first['correct'])))
            assert generated == b['generated']
    names = list(observations[ARMS[0]])
    anchor = np.asarray([observations[ARMS[0]][key] for key in names])
    qids = sorted({q for q, _, _ in names})
    positions = {q: i for i, q in enumerate(qids)}
    indexes = [positions[q] for q, _, _ in names]
    counts = np.bincount(indexes)
    samples = np.random.default_rng(102593).integers(len(qids), size=(16000, len(qids)))
    n = counts[samples].sum(axis=1)
    effects = {}
    for arm in ARMS[1:]:
        d = np.asarray([observations[arm][key] for key in names]) - anchor
        grouped = np.bincount(indexes, weights=d)
        interval = grouped[samples].sum(axis=1) / n
        effects[arm] = dict(paired_accuracy_delta=float(d.mean()), ci95=np.quantile(interval, [.025, .975]).tolist())
    result = dict(created=utc(), source_questions=len(qids), contexts=len(selected),
        metrics=bills, vs_full_verify=effects, registration=digest(REG), batch_hashes=proof)
    write(OUT / 'AUDIT.json', result)
    print({k: v for k, v in result.items() if k != 'batch_hashes'})


def run():
    frozen = verify_inputs(REG, digest(REG))
    plan, selected = paths()
    assert list(selected) == list(map(tuple, frozen['contexts']))
    OUT.mkdir(exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(frozen, plan, selected)
        audit(frozen, selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run'))
    {'register': register, 'run': run}[parser.parse_args().mode]()
