"""Bound tree replay at numerical cutpoint ties, without relaxing raw outcomes.

Independently refitted parameters must already match. Only branches within
1e-11 of their serialized standardized-feature cutpoint may take either side.
Every stored output must fall in the resulting analytic transform bounds.
"""
from __future__ import annotations

import numpy as np

from scripts.advantage_head import inputs, prior_targets
from scripts.audit_compare_study import require
from scripts.joint_actions_v2 import ACTION_IDS, SPECS
from scripts.semantic_advantage_head import project

CUTPOINT_RADIUS = 1e-11


def tree_bounds(tree, row, radius=CUTPOINT_RADIUS):
    if 'value' in tree:
        value = np.asarray(tree['value'], float)
        return value, value, 0
    difference = row[tree['feature']]-tree['threshold']
    if abs(difference) <= radius:
        lo, hi, count = tree_bounds(tree['left'], row, radius)
        ll, hh, other = tree_bounds(tree['right'], row, radius)
        return np.minimum(lo, ll), np.maximum(hi, hh), count+other+1
    return tree_bounds(tree['left'] if difference < 0 else tree['right'], row, radius)


def check_predictions(model, states, priors, hidden, saved):
    require(model['kind'] in ('boost40', 'semantic_boost40'), 'Tree replay is not a ridge exception')
    x = inputs(states, priors)
    if model['kind'] == 'semantic_boost40':
        x = np.c_[x, project(model['projection'], hidden)]
    x = np.clip((x-model['mean'])/model['scale'], -6., 6.)
    base = prior_targets(priors)
    low, high = base.copy(), base.copy()
    ambiguous = []
    for i, row in enumerate(x):
        for j, action in enumerate(ACTION_IDS):
            head = model['heads'][action]
            low[i, j] += head['bias']; high[i, j] += head['bias']
            count = 0
            for tree in head['trees']:
                lo, hi, nodes = tree_bounds(tree, row)
                low[i, j] += head['learning_rate']*lo
                high[i, j] += head['learning_rate']*hi
                count += nodes
            if count:
                state = states[i].to_dict() if hasattr(states[i], 'to_dict') else states[i]
                ambiguous.append(dict(problem_id=state.get('problem_id'), action=action,
                                      near_cutpoint_nodes=count))
    stop_low, stop_high = np.clip(low[:, 0, 0], 0, 1), np.clip(high[:, 0, 0], 0, 1)
    require(len(saved) == len(states), 'Missing serialized tree predictions')
    for i, values in enumerate(saved):
        require(set(values) == set(ACTION_IDS), 'Tree action set changed')
        for j, action in enumerate(ACTION_IDS):
            gl, gh = (0., 0.) if j == 0 else (float(np.clip(low[i, j, 0], -1, 1)),
                                               float(np.clip(high[i, j, 0], -1, 1)))
            bounds = dict(gain_over_stop=(gl, gh),
                probability=(float(np.clip(stop_low[i]+gl, 0, 1)),
                             float(np.clip(stop_high[i]+gh, 0, 1))),
                action_tokens=tuple(np.clip(np.expm1(np.clip([low[i,j,1], high[i,j,1]], 0, 4))*1024,
                    1, 4096+SPECS[action][1])),
                submitted_tokens=tuple(np.clip(np.expm1(np.clip([low[i,j,2], high[i,j,2]], 0, 5))*1024,
                    1, 32768)))
            require(set(values[action]) == set(priors[i][action]) | {'gain_over_stop', 'prior_stop_probability'},
                    'Tree prediction fields changed')
            for field, (lo, hi) in bounds.items():
                require(lo-1e-7 <= values[action][field] <= hi+1e-7,
                    f'Tree output not explained by near-cutpoint roundoff: {i}/{action}/{field}')
            for field in set(priors[i][action])-set(bounds):
                require(values[action][field] == priors[i][action][field], 'Non-tree field changed')
            require(abs(values[action]['prior_stop_probability']-priors[i]['STOP']['probability']) < 1e-7,
                    'Frozen STOP prior changed')
    return dict(kind=model['kind'], queries=len(states), standardized_cutpoint_radius=CUTPOINT_RADIUS,
        ambiguous_state_actions=ambiguous,
        outputs_checked_by_analytic_branch_bounds=True,
        outcome_or_cost_records_changed=False)
