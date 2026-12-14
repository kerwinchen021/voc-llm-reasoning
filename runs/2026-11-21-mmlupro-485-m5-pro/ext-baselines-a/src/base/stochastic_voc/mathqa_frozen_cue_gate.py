"""Freeze the earlier cue fit with a scalar-choice feature extractor."""

from fractions import Fraction
from pathlib import Path
import re

import numpy as np

from stochastic_voc import mathqa_selective_finalization_cue as source
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.mathqa_query_plan_development import WORDS
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings
from voc_controller.state import State, eligible, features, verification


CUE = source.paired.cue
FORECAST = source.study.ROOT / 'COST_FORECAST.json'
OUT = CUE.REG.with_name('FROZEN_CUE_GATE.json')
ACTIONS = ('STOP', 'CONTINUE', 'VERIFY', 'RESTART')


def vector(problem, state, values, cost_model):
    body, options = problem.question.rsplit(' Answer choices are ', 1)
    options = options.removesuffix('. Give the numerical value.').split(', ')
    terms = [float(bool(re.search(r'\b(?:' + cue + r')\b', body, re.I))) for cue in WORDS]
    query = [np.log1p(len(body)), np.log1p(len(re.findall(r'\d+(?:\.\d+)?', body))),
             np.log1p(len(body.split('.'))), float(any('/' in x for x in options)), *terms]
    thought = state.text
    counts = [len(state.reasoning) / 256, np.log1p(thought.count('=')),
              np.log1p(len(re.findall(r'\d+(?:\.\d+)?', thought))), np.log1p(thought.count('\n')),
              np.log1p(len(re.findall(r'\b(thus|therefore|answer|result)\b', thought, re.I)))]
    row = np.asarray([query + counts + [float(a == 'STOP') for a in ACTIONS]])
    forecast = float(source.study.prior.forecast.cost.predict(cost_model, row)[0])
    check = verification(thought)
    witness = bool(check and check['valid'] and Fraction(check['computed_left']) in map(Fraction, options))
    margins = [values[a] - values['STOP'] if a in values else 0. for a in ACTIONS[1:]]
    return [float(witness), float(state.finish_reason == 'think_end'),
            float(check is not None and not check['valid']), forecast / 1024,
            *margins, *features(state), *query]


def score(frozen, vector):
    standardized = (vector - np.asarray(frozen['feature_mean'])) / np.asarray(frozen['feature_scale'])
    quality, saved = standardized @ np.asarray(frozen['coefficients']) + frozen['outcome_mean']
    weight, floor = frozen['rule']
    use_cue = bool(quality >= floor and quality + weight * saved / 1024 >= 0 and saved > 0)
    return use_cue, float(quality), float(saved)


def freeze():
    if OUT.exists():
        raise FileExistsError(OUT)
    verify_inputs(source.REG, digest(source.REG))
    plan, reference, base, x, y, cheap, ids, draws = source.frame()
    _, population = CUE.records()
    cfg, _ = settings(source.study.ROOT / 'controller.json')
    bank = {p.id: p for p in load_problems(cfg.data)[0]}
    original = plan['original']
    router = FrozenQAdapter(original['path'], expected_sha256=original['sha256'])
    cost_model = CUE.read(FORECAST)['models']['prefix_and_q_action']['model']
    measured = []
    for i, j in zip(ids, draws, strict=True):
        q, seed = plan['ids'][i], plan['seeds'][j]
        state = State.from_dict(population[q, seed]['original_state'])
        action, values, _, _ = router.predict(state, eligible(state, 512, 4096))
        assert action == 'STOP'
        measured.append(vector(bank[q], state, values, cost_model))
    assert np.allclose(measured, x, rtol=0, atol=1e-12)
    center, scale, outcome = x.mean(axis=0), np.maximum(x.std(axis=0), .15), y.mean(axis=0)
    design = (x - center) / scale
    coefficients = np.linalg.solve(design.T @ design + 10 * np.eye(x.shape[1]), design.T @ (y - outcome))
    rule = CUE.read(source.OUT)['fitted_rule']
    sources = (Path(__file__), source.REG, source.OUT, CUE.REG, source.paired.OUT, FORECAST)
    frozen = dict(created=utc(), rule=rule, feature_mean=center.tolist(), feature_scale=scale.tolist(),
        coefficients=coefficients.tolist(), outcome_mean=outcome.tolist(), cost_model=cost_model,
        original_q=original, fit_states=len(x), fit_questions=len(set(ids)),
        scope='Reconstruct the development gate using only the problem, native STOP checkpoint and '
              'fixed Q values. Match the registered development feature vectors at every fitted state. '
              'The fit may read only the paid earlier MathQA paths and their causal checkpoint features.',
        sha256={str(path): digest(path) for path in sources})
    use = np.asarray([score(frozen, row)[0] for row in measured])
    policy = base.copy()
    policy[ids[use], draws[use]] = cheap[use]
    fitted = CUE.read(source.OUT)['fitted']
    for key, value in source.score(reference, policy).items():
        assert np.allclose(value, fitted[key], rtol=0, atol=1e-12), key
    write(OUT, frozen)
    print(dict(states=len(x), cue_selected=int(use.sum()), rule=rule, sha256=digest(OUT)))


if __name__ == '__main__':
    freeze()
