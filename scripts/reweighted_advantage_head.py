"""Training-only gain sensitivity study; the deployed study remains frozen.

Only correctness contrasts change. Token predictions and the calibrated
physical cost model are inherited from the frozen selected head.
"""
from __future__ import annotations

import numpy as np

from scripts.advantage_head import inputs, prior_targets
from scripts.audit_compare_study import require
from scripts.joint_actions_v2 import ACTION_IDS
from scripts.semantic_advantage_head import weighted_ridge


def features(states, priors, hidden):
    h = np.asarray(hidden, float)
    require(h.ndim == 2 and len(h) > 0 and len(h) == len(states)
        and np.isfinite(h).all(), 'Invalid frozen semantic inputs')
    h = (h-h.mean(1, keepdims=True))/np.maximum(h.std(1, keepdims=True), 1e-6)
    return np.c_[inputs(states, priors), h]


def fit(items, priors, hidden, alpha=1000., old_weight=.25, coherent=True, old_count=640):
    require(len(items) == len(priors) == len(hidden) and len(items) > old_count
        and 0 <= old_weight <= 2 and alpha > 0, 'Invalid gain sensitivity inputs')
    x = features([r['state'] for r in items], priors, hidden)
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.
    x = np.clip((x-mean)/scale, -6., 6.)
    prior = prior_targets(priors)[:, :, 0]
    weights = np.ones(len(items)); weights[:old_count] = old_weight
    heads = {}
    for j, action in enumerate(ACTION_IDS):
        ids = np.array([i for i, row in enumerate(items) if action in row['observed']], dtype=int)
        require(len(ids) > 0, 'An action has no real observed labels')
        truth = np.array([items[i]['observed'][action][0] for i in ids])
        if j:
            truth -= np.array([items[i]['observed']['STOP'][0] for i in ids])
        design = np.c_[np.ones(len(ids)), x[ids]]
        penalty = np.full(design.shape[1], alpha); penalty[0] = 1.
        coefficient = weighted_ridge(design, (truth-prior[ids, j])[:, None], weights[ids], penalty)
        heads[action] = dict(coefficients=coefficient[:, 0].tolist(),
            observed_questions=len(ids), effective_label_weight=float(weights[ids].sum()))
    return dict(schema='reweighted_stop_relative_gain_v1', alpha=alpha,
        old_question_weight=old_weight, coherent=coherent,
        mean=mean.tolist(), scale=scale.tolist(), heads=heads,
        serving_cost_predictions_reused=True, extra_encoder_forwards=0,
        input_contains_action_outcomes=False)


def predict(model, states, priors, serving_values, hidden):
    require(model['schema'] == 'reweighted_stop_relative_gain_v1'
        and len(states) == len(priors) == len(serving_values) == len(hidden),
        'Invalid gain sensitivity deployment')
    x = np.clip((features(states, priors, hidden)-model['mean'])/model['scale'], -6., 6.)
    prior = prior_targets(priors)[:, :, 0]
    design = np.c_[np.ones(len(x)), x]
    for j, action in enumerate(ACTION_IDS):
        prior[:, j] += design@np.asarray(model['heads'][action]['coefficients'])
    result = []
    for i, row in enumerate(serving_values):
        stop = float(np.clip(prior[i, 0], 0., 1.)); values = {}
        for j, action in enumerate(ACTION_IDS):
            gain = 0. if j == 0 else float(np.clip(prior[i, j], -1., 1.))
            if model['coherent']:
                gain = float(np.clip(gain, -stop, 1.-stop))
            values[action] = dict(row[action], gain_over_stop=gain,
                probability=float(np.clip(stop+gain, 0., 1.)),
                prior_stop_probability=priors[i]['STOP']['probability'])
        result.append(values)
    return result
