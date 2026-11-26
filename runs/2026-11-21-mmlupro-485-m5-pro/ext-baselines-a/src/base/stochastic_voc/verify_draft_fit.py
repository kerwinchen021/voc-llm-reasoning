"""Fit and freeze a controller that acts on a paid compact draft."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_draft import OPTIONS, answer, available, choose, scores, vector
from stochastic_voc.verify_draft_bridge import DESIGN, ORIGINAL, ROOT, verify_inputs
from stochastic_voc.verify_gate_fit import fold_assignment, ridge, standardize
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State, verification


OUTPUT = Path('artifacts/stochastic-verify-draft-v2')
TERMINAL = ('numeric', 'agreement_or_checked')
PRICES = (0., .0625, .125, .25, .5, 1., 2.)
MARGINS = (-.02, 0., .025)
FLOORS = (-.12, -.06, -.02, 0., .025)
ALPHAS = (12., 48.)


def needs_original(draft, result, terminal):
    candidate = answer(result['text'])
    if candidate is None:
        return True
    if terminal == 'numeric' or candidate == answer(draft['text']):
        return False
    claim = verification(result['text'])
    return not (claim is not None and claim['valid'] and candidate == answer(claim['claimed_right']))


def load(raw, reg=ROOT/'REGISTRATION.json'):
    plan = verify_inputs(reg, digest(reg))
    manifest = json.loads((raw/'manifest.json').read_text())
    assert manifest['status'] == 'complete' and manifest['training_only'] and not manifest['errors']
    assert manifest['registration_sha256'] == digest(reg) and not manifest['confirmation_generated']
    observed = read_jsonl(raw/'rollouts.jsonl')
    history = read_jsonl(Path(plan['source']))
    assert len(observed) == len(history) == manifest['completed_states'] == plan['questions']
    by_id = {r['state_id']: r['branches'] for r in observed}
    assert len(by_id) == len(observed)
    adapter = FrozenQAdapter(ORIGINAL, expected_sha256=plan['sha256'][str(ORIGINAL)])
    result = []
    caps = plan['caps']
    for item in history:
        state, branches = State.from_dict(item['state']), by_id[item['state_id']]
        assert state.id == item['state_id'] and set(branches) == set(caps)
        for branch, row in branches.items():
            assert len(row['token_ids']) <= caps[branch]
            assert row['correct'] == grade_answer(row['text'], item['gold'], item['grader']).correct
        greedy = adapter.predict(state, item['eligible'])[0]
        rows = item['historical'][greedy]
        baseline = (float(np.mean([r['correct'] for r in rows])),
                    len(state.reasoning) + float(np.mean([r['tokens'] for r in rows])))
        draft = branches['DRAFT']
        result.append(dict(state=state, allowed=item['eligible'], weight=item['sample_weight'],
                           draft=draft, branches=branches, baseline=baseline, question=state.question,
                           x=vector(state.question, draft)))
    return result, adapter.sha256


def outcomes(row, terminal):
    draft, branches = row['draft'], row['branches']
    paid = len(draft['token_ids'])
    original_acc, original_tokens = row['baseline']
    values = {}
    for variant in available(draft):
        if variant == 'STOP':
            values[variant] = (float(draft['correct']), paid, False)
        elif variant == 'ORIGINAL':
            values[variant] = (original_acc, paid+original_tokens, True)
        else:
            branch = branches[variant]
            cost = paid + len(branch['token_ids'])
            reuse = needs_original(draft, branch, terminal)
            values[variant] = (original_acc if reuse else float(branch['correct']),
                               cost+original_tokens if reuse else cost, reuse)
    return values


def fit(rows, values, alpha):
    weights = np.asarray([r['weight'] for r in rows])
    features = np.asarray([r['x'] for r in rows])
    mean, scale = standardize(features, weights)
    z = np.c_[np.ones(len(rows)), (features - mean) / scale]
    quality, tokens = {}, {}
    for variant in OPTIONS:
        idx = [i for i, val in enumerate(values) if variant in val]
        labels = np.asarray([[values[i][variant][0] - rows[i]['baseline'][0],
                              values[i][variant][1] - len(rows[i]['draft']['token_ids'])] for i in idx])
        quality[variant] = ridge(z[idx], labels[:, 0], weights[idx], alpha).tolist()
        tokens[variant] = ridge(z[idx], labels[:, 1], weights[idx], alpha).tolist()
    return dict(mean=mean.tolist(), scale=scale.tolist(), quality=quality, tokens=tokens)


def evaluate(rows, possibilities, choices, predictions):
    w = np.asarray([r['weight'] for r in rows])
    picks = np.asarray([v[a] for v, a in zip(possibilities, choices, strict=True)])
    base = np.asarray([r['baseline'] for r in rows])
    accuracy, output, backoff = np.average(picks, axis=0, weights=w)
    base_acc, base_tokens = np.average(base, axis=0, weights=w)
    expected = np.asarray([p[a] for p, a in zip(predictions, choices, strict=True)])
    return dict(accuracy=float(accuracy), accuracy_difference=float(accuracy-base_acc),
                baseline_accuracy=float(base_acc), output=float(output), baseline_output=float(base_tokens),
                output_saving=float(1-output/base_tokens), original_fallback_rate=float(backoff),
                selected_token_wape=float(np.dot(w, np.abs(expected-picks[:, 1]))/np.dot(w, picks[:, 1])),
                action_counts=dict(Counter(choices)))


def train(raw, output, reg=ROOT/'REGISTRATION.json', design=DESIGN):
    if output.exists():
        raise FileExistsError(output)
    rows, original_sha = load(raw, reg)
    folds = fold_assignment(rows)
    candidates = []
    controls = {}
    for terminal in TERMINAL:
        values = [outcomes(row, terminal) for row in rows]
        for alpha in ALPHAS:
            oof = {}
            for fold in range(5):
                train_indices = np.flatnonzero(folds != fold)
                model = fit([rows[i] for i in train_indices], [values[i] for i in train_indices], alpha)
                for i in np.flatnonzero(folds == fold):
                    oof[i] = scores(model, rows[i]['question'], rows[i]['draft'])
            predictions = [oof[i][1] for i in range(len(rows))]
            controls[f'{terminal}|{alpha}'] = {
                a: evaluate(rows, values, [a if a in v else 'ORIGINAL' for v in values], predictions)
                for a in OPTIONS}
            for price, threshold, margin in product(PRICES, FLOORS, MARGINS):
                recipe = dict(terminal=terminal, alpha=alpha, price=price, min_gain=threshold, verify_margin=margin)
                picks = [choose(oof[i], recipe) for i in range(len(rows))]
                metrics = evaluate(rows, values, picks, predictions)
                candidates.append(dict(recipe=recipe, metrics=metrics))
    passed = [r for r in candidates if r['metrics']['accuracy_difference'] >= .001 - 1e-12]
    if passed:
        selected = min(passed, key=lambda r: (r['metrics']['output'], -r['metrics']['accuracy']))
    else:
        selected = min(candidates, key=lambda r: (-r['metrics']['accuracy'], r['metrics']['output']))
    recipe = selected['recipe']
    fit_data = [outcomes(row, recipe['terminal']) for row in rows]
    write(output/'FROZEN.json', dict(created_utc=utc(), training_questions=len(rows),
        original_sha256=original_sha, training_registration=digest(reg),
        raw_source_sha256=digest(raw/'rollouts.jsonl'), design_sha256=digest(design), fit_sha256=digest(__file__),
        model=fit(rows, fit_data, recipe['alpha']), recipe=recipe, out_of_fold=selected['metrics'],
        available_actions=list(OPTIONS), passing_recipes=len(passed), confirmation_generated=False))
    write(output/'CROSS_FIT.json', dict(candidates=candidates, controls=controls,
        folds={row['state'].problem_id: int(fold) for row, fold in zip(rows, folds, strict=True)}))
    print(json.dumps(dict(selected=selected, passing=len(passed),
        draft_valid=sum(answer(r['draft']['text']) is not None for r in rows),
        draft_correct=sum(r['draft']['correct'] for r in rows),
        controls=controls[f"{recipe['terminal']}|{recipe['alpha']}"])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('raw', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--registration', type=Path, default=ROOT/'REGISTRATION.json')
    parser.add_argument('--design', type=Path, default=DESIGN)
    args = parser.parse_args()
    train(args.raw, args.output, args.registration, args.design)
