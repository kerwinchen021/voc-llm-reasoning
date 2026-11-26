"""Measure an equation cue after the frozen native STOP decision."""

import argparse
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from stochastic_voc import mathqa_continuation_depth_development as earlier
from stochastic_voc import mathqa_validation_extension_online as source
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.mathqa_finalization_cost_forecast import TOKENIZER
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import settings
from voc_controller.state import State


REG = Path('research/stochastic_voc/mathqa-finalization-cue-v1-development/REGISTRATION.json')
OUT = Path('outputs/stochastic-mathqa-finalization-cue-v1-development-metal')
SUFFIXES = {'standard': '', 'equation_cue': 'Using the reasoning above, the remaining calculation is:\n'}
CAP = 640
N = 400


def read(path):
    return json.loads(path.read_text())


def records():
    plan = verify_inputs(source.REG, digest(source.REG))
    measured = read(source.OUTPUT / 'AUDIT.json')
    assert measured['registration_sha256'] == digest(source.REG)
    rows = {}
    for path, ids, seed in source.groups(plan):
        assert digest(path) == measured['batch_hashes'][str(path)]
        saved = read(path)['arms']['candidate']['rows']
        assert [(r['problem_id'], r['seed']) for r in saved] == [(q, seed) for q in ids]
        rows.update(((row['problem_id'], seed), row) for row in saved)
    return plan, rows


def register():
    if REG.exists():
        raise FileExistsError(REG)
    plan, rows = records()
    stopped = {q for (q, _), row in rows.items() if row.get('raw', {}).get('action') == 'STOP'}
    cohort = sorted(stopped, key=lambda q: sha256(f'cue-mathqa|{q}'.encode()).digest())[:N]
    assert len(cohort) == N
    keys = [[q, seed] for q in cohort for seed in plan['seeds'] if rows[q, seed].get('raw', {}).get('action') == 'STOP']
    files = (Path(__file__), source.REG, source.OUTPUT / 'AUDIT.json',
             Path(earlier.__file__), TOKENIZER)
    write(REG, dict(created=utc(), questions=N, cases=keys, cap=CAP, suffixes=SUFFIXES,
        scope='Exploratory paired generations on completed MathQA development traces. Hash-select '
              'questions with a frozen STOP action in either seed. Preserve the already-paid '
              'native prefix and action. Compare the two finalization cues under the same cap, '
              'VERIFY and conditional RESTART. Charge the first finalization prompt, all emitted '
              'tokens and the measured component time. No new question-level generalization claim.',
        sha256={str(path): digest(path) for path in files}))
    print(dict(questions=N, selected_states=len(keys), registration_sha256=digest(REG)))


def collect(frozen, plan, rows):
    backend, _, bank = source.prior.factory.backend_for(source.REG, plan)
    for offset in range(0, len(frozen['cases']), 8):
        path = OUT / f'{offset // 8:03d}.json'
        keys = frozen['cases'][offset:offset + 8]
        if path.exists():
            saved = read(path)
            assert saved['cases'] == keys and saved['registration_sha256'] == digest(REG)
            continue
        batch = [rows[q, seed] for q, seed in keys]
        states = [State.from_dict(row['original_state']) for row in batch]
        order = list(SUFFIXES)
        random.Random(derived_seed(102263, str(offset), OUT.name)).shuffle(order)
        measured = {}
        for key in order:
            start = perf_counter()
            cue = frozen['suffixes'][key]
            extra = backend.encode(cue) if cue else []
            suffixes = [row['raw']['finalization_token_ids'] + extra for row in batch]
            prompts = [list(s.prompt + s.reasoning) + suffix for s, suffix in zip(states, suffixes, strict=True)]
            seeds = [derived_seed(row['raw']['seed'], s.id, 'answer') for row, s in zip(batch, states, strict=True)]
            answers = backend.generate_many([(p, CAP, seed, False) for p, seed in zip(prompts, seeds, strict=True)])
            arm = []
            for state, row, answer, suffix in zip(states, batch, answers, suffixes, strict=True):
                problem = bank[row['problem_id']]
                raw = dict(row['raw'], answer=asdict(answer), finalization_token_ids=suffix)
                case = dict(row, raw=raw, correct=source.prior.short.score(problem, answer.text),
                            output_tokens=len(state.reasoning) + len(answer.token_ids))
                arm.append((case, problem))
            terminal = earlier.terminal(backend, arm)
            measured[key] = dict(seconds=perf_counter() - start,
                first_input=list(map(len, prompts)), terminal=terminal, answers=list(map(asdict, answers)))
        earlier.dev.late.old.atomic(path, dict(cases=keys, arms=measured, order=order,
            registration_sha256=digest(REG)))
        print(dict(states=offset + len(keys), target=len(frozen['cases'])), flush=True)


def audit(frozen, plan, rows):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    config, _ = settings(source.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(config.data)[0]}
    grades, times = [], []
    for offset in range(0, len(frozen['cases']), 8):
        block = read(OUT / f'{offset // 8:03d}.json')
        keys = block['cases']
        assert keys == frozen['cases'][offset:offset + 8] and block['registration_sha256'] == digest(REG)
        times.append([block['arms'][key]['seconds'] for key in SUFFIXES])
        for i, (q, seed) in enumerate(keys):
            values = []
            base = rows[q, seed]
            for mode in SUFFIXES:
                arm = block['arms'][mode]
                first, terminal = arm['answers'][i], arm['terminal'][i]
                text = tokenizer.decode(first['token_ids'], skip_special_tokens=True)
                assert text == first['text']
                answer = text
                paid = len(base['original_state']['reasoning']) + len(first['token_ids'])
                if first['finish_reason'] == 'length':
                    answer = source.screen.late.usable_option(bank[q],
                        source.prior.short.complete_box(text)) or text
                for stage in ('verify', 'restart'):
                    if terminal[stage]:
                        result = terminal[stage]
                        answer = result['accepted'] or ''
                        paid += result['tokens']
                hit = source.prior.short.score(bank[q], answer)
                assert paid == terminal['tokens'] and hit == terminal['grade']
                values.append([int(hit), paid, arm['first_input'][i]])
            grades.append((q, seed, values))
    values = np.asarray([v for _, _, v in grades])
    seed_means = {str(seed): values[[t == seed for _, t, _ in grades]].mean(axis=0).tolist() for seed in plan['seeds']}
    write(OUT / 'AUDIT.json', dict(created=utc(), questions=frozen['questions'], paired_states=len(grades),
        arms=list(SUFFIXES), metrics=['accuracy', 'full_generated_tokens', 'first_finalization_input_tokens'],
        paired_means=values.mean(axis=0).tolist(), means_by_seed=seed_means,
        measured_component_seconds=np.sum(times, axis=0).tolist(), registration_sha256=digest(REG),
        scope='Fixed paid native prefixes. Measured time covers finalization and terminal rescue.'))


def run():
    frozen = verify_inputs(REG, digest(REG))
    plan, rows = records()
    OUT.mkdir(exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(frozen, plan, rows)
        audit(frozen, plan, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('register', 'run'))
    {'register': register, 'run': run}[parser.parse_args().mode]()
