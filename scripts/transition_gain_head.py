"""Learn paired correction and harm probabilities without observing future labels."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.advantage_design import TRAIN_ACTIONS
from scripts.advantage_head import inputs
from scripts.audit_compare_study import require

ACTIONS = tuple(a for a in TRAIN_ACTIONS if a != 'STOP')


def features(states, priors, hidden, mode):
    require(mode in ('causal', 'semantic_full'), 'Unknown transition feature mode')
    x = inputs(states, priors)
    if mode == 'semantic_full':
        h = np.asarray(hidden, float)
        require(h.shape == (len(states), 1024) and np.isfinite(h).all(),
                'Wrong frozen representation')
        h = (h-h.mean(1, keepdims=True))/np.maximum(h.std(1, keepdims=True), 1e-6)
        x = np.c_[x, h]
    return x


def counts(items, action, stop_correct):
    """Binomial counts conditional on paired STOP; never infer joint labels."""
    totals, successes = [], []
    for item in items:
        pairs = item['paired_outcomes']
        require('STOP' in pairs and len(pairs['STOP']) == 2, 'Missing paired STOP')
        if action not in pairs:
            totals.append(0); successes.append(0); continue
        require(len(pairs[action]) == 2 and all(type(v) in (int, bool)
            and v in (0, 1) for a in ('STOP', action) for v in pairs[a]),
            'Use two actual binary paired outcomes')
        selected = [r for r in (0, 1) if pairs['STOP'][r] == stop_correct]
        totals.append(len(selected))
        successes.append(sum(1-pairs[action][r] if stop_correct
            else pairs[action][r] for r in selected))
    return np.asarray(totals, float), np.asarray(successes, float)


def fit_logit(x, offset, totals, successes, alpha):
    ids = np.flatnonzero(totals)
    require(len(ids) >= 8, 'Too few genuinely observed conditional prefixes')
    design = np.c_[np.ones(len(ids)), x[ids]]
    offset, n, y = offset[ids], totals[ids], successes[ids]
    penalty = np.full(design.shape[1], alpha); penalty[0] = .25

    def objective(coef):
        z = offset+design@coef
        loss = np.sum(n*np.logaddexp(0., z)-y*z)+.5*np.dot(penalty, coef*coef)
        gradient = design.T@(n*expit(z)-y)+penalty*coef
        return loss, gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B',
        options=dict(maxiter=400, ftol=1e-11, gtol=1e-7, maxls=40))
    loss, gradient = objective(result.x)
    require(np.isfinite(result.x).all() and np.isfinite(loss)
        and (result.success or np.max(np.abs(gradient)) < 1e-4),
        'Conditional logistic fit did not converge')
    return dict(coefficients=result.x.tolist(), observed_prefixes=len(ids),
        paired_binary_observations=int(n.sum()), conditional_successes=int(y.sum()),
        objective=float(loss), gradient_max=float(np.max(np.abs(gradient))),
        iterations=int(result.nit), optimizer_success=bool(result.success))


def fit(items, priors, hidden, alpha=100., feature_mode='causal'):
    require(len(items) == len(priors) == len(hidden) and len(items) in (192, 256)
        and alpha in (10., 100., 1000., 10000.), 'Changed fixed transition design')
    require(all('paired_outcomes' in r for r in items), 'Never impute old aggregate joint outcomes')
    x = features([r['state'] for r in items], priors, hidden, feature_mode)
    mean, scale = x.mean(0), x.std(0); scale[scale < 1e-6] = 1.
    x = np.clip((x-mean)/scale, -6., 6.)
    heads = {}
    for action in ACTIONS:
        prior = np.clip([r[action]['probability'] for r in priors], 1e-4, 1-1e-4)
        heads[action] = {}
        for label, condition, offset in (('correction', 0, logit(prior)),
                ('harm', 1, logit(1-prior))):
            n, y = counts(items, action, condition)
            heads[action][label] = fit_logit(x, offset, n, y, alpha)
    return dict(schema='paired_transition_gain_v1', alpha=alpha, feature_mode=feature_mode,
        mean=mean.tolist(), scale=scale.tolist(), heads=heads,
        fitting_question_ids=[r['state']['problem_id'] for r in items],
        formula='gain=(1-p_stop)*P(action_correct|stop_wrong)-p_stop*P(action_wrong|stop_correct)',
        old_frozen_encoder_questions=640, old_aggregate_joint_labels_imputed=False,
        stop_and_cost_heads_frozen=True, extra_encoder_forwards=0,
        future_outcomes_in_deployment_features=False)


def predict(model, states, priors, serving_values, hidden):
    require(model['schema'] == 'paired_transition_gain_v1'
        and len(states) == len(priors) == len(serving_values) == len(hidden),
        'Wrong transition head')
    x = np.clip((features(states, priors, hidden, model['feature_mode'])-model['mean'])/model['scale'], -6., 6.)
    design = np.c_[np.ones(len(x)), x]
    prediction = {}
    for action in ACTIONS:
        prior = np.clip([r[action]['probability'] for r in priors], 1e-4, 1-1e-4)
        head = model['heads'][action]
        prediction[action] = (expit(logit(prior)+design@np.asarray(head['correction']['coefficients'])),
            expit(logit(1-prior)+design@np.asarray(head['harm']['coefficients'])))
    result = []
    for i, row in enumerate(serving_values):
        values = {a: dict(v) for a, v in row.items()}; stop = row['STOP']['probability']
        values['STOP']['gain_over_stop'] = 0.
        for action in ACTIONS:
            correction, harm = (float(v[i]) for v in prediction[action])
            success = float(stop*(1-harm)+(1-stop)*correction)
            require(0 <= success <= 1, 'Incoherent transition success probability')
            values[action].update(probability=success, gain_over_stop=success-stop,
                correction_given_stop_error=correction, harm_given_stop_correct=harm)
        require(all(values[a]['action_tokens'] == row[a]['action_tokens']
            and values[a]['submitted_tokens'] == row[a]['submitted_tokens'] for a in row),
            'Frozen serving-cost forecast changed')
        result.append(values)
    return result
