"""Fit an early gate from the paired STOP finalization cue outcomes."""

from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from stochastic_voc import mathqa_finalization_cue_audit as paired
from stochastic_voc import mathqa_late_rescue_transfer as ridge
from stochastic_voc import mathqa_validation_extension_online as study
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.mathqa_query_plan_development import query_features
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings
from voc_controller.state import State, eligible, features, verification


OUT = paired.cue.OUT / 'SELECTIVE_CUE_AUDIT.json'
REG = paired.cue.REG.with_name('SELECTIVE_CUE_ADDENDUM.json')
GRID = tuple(product((0., .15, .35, .7), (-.06, -.025, 0., .04)))


def frame():
    cue = paired.cue
    plan, population = cue.records()
    fresh = cue.read(paired.OUT)
    assert fresh['source_sha256'] == digest(cue.OUT / 'AUDIT.json')
    config, _ = settings(study.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(config.data)[0]}
    positions = {q: i for i, q in enumerate(plan['ids'])}
    seeds = {s: j for j, s in enumerate(plan['seeds'])}
    prior = plan['original']
    router = FrozenQAdapter(prior['path'], expected_sha256=prior['sha256'])
    shape = (len(bank), len(seeds), 2)
    original, base = np.empty(shape), np.empty(shape)
    original_proof = cue.read(study.OUTPUT / 'AUDIT.json')
    for path, ids, seed in study.groups(plan):
        assert digest(path) == original_proof['batch_hashes'][str(path)]
        rows = cue.read(path)['arms']['original70']['rows']
        for q, row in zip(ids, rows, strict=True):
            assert q == row['problem_id'] and seed == row['seed']
            original[positions[q], seeds[seed]] = row['correct'], row['output_tokens']
    for (q, seed), row in population.items():
        base[positions[q], seeds[seed]] = row['correct'], row['output_tokens']
    ids, draws, inputs, change, answers = [], [], [], [], []
    costs = study.prior.forecast.cost
    finalizer = cue.read(study.ROOT / 'COST_FORECAST.json')['models']['prefix_and_q_action']['model']
    for name, checksum in fresh['batch_hashes'].items():
        path = Path(name)
        assert digest(path) == checksum
        b = cue.read(path)
        for i, (question, seed) in enumerate(b['cases']):
            reading = population[question, seed]
            state = State.from_dict(reading['original_state'])
            action, values, _, _ = router.predict(state, eligible(state, 512, 4096))
            assert action == 'STOP'
            problem = bank[question]
            check = verification(state.text)
            options = {Fraction(v) for v in study.screen.late.archive.numeric_choices(problem.question).values()}
            witness = bool(check and check['valid'] and Fraction(check['computed_left']) in options)
            prefix = study.prior.forecast.phase.feature_layout(problem, reading)[3]
            forecast = float(costs.predict(finalizer, np.asarray([prefix]))[0])
            q = [values[a] - values['STOP'] if a in values else 0. for a in ('CONTINUE', 'VERIFY', 'RESTART')]
            inputs.append([float(witness), float(state.finish_reason == 'think_end'),
                float(check is not None and not check['valid']), forecast / 1024.,
                *q, *features(state), *query_features(problem)])
            old, new = [b['arms'][arm]['terminal'][i] for arm in cue.SUFFIXES]
            answers.append([new['grade'], new['tokens']])
            change.append([int(new['grade']) - int(old['grade']), old['tokens'] - new['tokens']])
            ids.append(positions[question])
            draws.append(seeds[seed])
    return plan, original, base, np.asarray(inputs), np.asarray(change), np.asarray(answers), np.asarray(ids), np.asarray(draws)


def score(reference, policy):
    mean = policy.mean(axis=(0, 1))
    return dict(accuracy=float(mean[0]), tokens=float(mean[1]),
        seed_gain=(policy[:, :, 0] - reference[:, :, 0]).mean(axis=0).tolist(),
        token_saving=float(1 - mean[1] / reference[:, :, 1].mean()))


def run():
    if OUT.exists():
        raise FileExistsError(OUT)
    cue = paired.cue
    files = (Path(__file__), cue.REG, paired.REG, paired.OUT, study.REG, Path(ridge.__file__))
    if not REG.exists():
        write(REG, dict(created=utc(), prices=GRID,
            design='Predict same-prefix quality and token differences from causal pre-finalization features. '
                   'On training folds, select the most token-saving rule with +0.1 accuracy points or '
                   'better in both seeds versus Original70. Evaluate whole-question folds with both seeds '
                   'in the same fold. This is a development reconstruction of an earlier study.',
            sha256={str(p): digest(p) for p in files}))
    verify_inputs(REG, digest(REG))
    plan, original, base, x, y, cheap, ids, draws = frame()
    folds = np.asarray([int.from_bytes(sha256(f'cue-select|{q}'.encode()).digest()[:4], 'big') % 5 for q in plan['ids']])

    def replace(chosen):
        result = base.copy()
        result[ids[chosen], draws[chosen]] = cheap[chosen]
        return result

    def select(mask):
        seen = mask[ids]
        _, prediction = ridge.regress({'x': x[seen], 'y': y[seen]}, {'x': x})
        options = [('standard', np.zeros(len(x), dtype=bool)), ('cue', np.ones(len(x), dtype=bool)),
                   ('verified_option', x[:, 0] > 0), ('finished_native', x[:, 1] > 0)]
        for weight, floor in GRID:
            quality, saved = prediction.T
            chosen = (quality >= floor) & (quality + weight * saved / 1024 >= 0) & (saved > 0)
            options.append(((weight, floor), chosen))
        feasible = []
        for key, chosen in options:
            result = replace(chosen)
            summary = score(original[mask], result[mask])
            if min(summary['seed_gain']) >= .001:
                feasible.append((summary['token_saving'], int(chosen.sum()), key, result))
        return max(feasible, key=lambda f: f[0])[2:] if feasible else ('standard', base)

    fits = []
    held = base.copy()
    for fold in range(5):
        fit, policy = select(folds != fold)
        fits.append(fit)
        held[folds == fold] = policy[folds == fold]
    fitted_rule, fitted = select(np.ones(len(folds), dtype=bool))
    result = dict(created=utc(), registration_sha256=digest(REG), source_questions=len(folds),
        acquired_states=len(x), acquired_questions=len(set(ids)), fitted_rule=fitted_rule,
        fitted=score(original, fitted), held=score(original, held), fold_rules=fits,
        controls={label: score(original, replace(mask)) for label, mask in
          [('standard', np.zeros(len(x), dtype=bool)), ('cue', np.ones(len(x), dtype=bool)),
           ('verified_option', x[:, 0] > 0), ('finished_native', x[:, 1] > 0)]})
    write(OUT, result)
    print(result)


if __name__ == '__main__':
    run()
