"""Portable counterfactual gains relative to STOP, with a frozen upstream encoder.

Only pre-action numeric state and frozen action predictions are inputs. Each
action is fitted on its own observed labels; unavailable actions are never
filled with a successful reference outcome. Deployment needs NumPy, not sklearn.
"""
from __future__ import annotations
import numpy as np
from scripts.audit_compare_study import require
from scripts.joint_actions_v2 import ACTION_IDS, SPECS
from scripts.lora_value_math import numeric

KINDS = ('ridge10', 'ridge100', 'boost40')


def budget_accuracy(costs, accuracy, cap):
    """Exact scalar one-resource mixture optimum, without plotting imports."""
    costs, accuracy = np.asarray(costs, float), np.asarray(accuracy, float)
    require(costs.ndim == accuracy.ndim == 1 and costs.shape == accuracy.shape
        and len(costs) and np.isfinite(np.r_[costs, accuracy, cap]).all()
        and (costs > 0).all(), 'Invalid measured mixture inputs')
    best = max([float(a) for c, a in zip(costs, accuracy) if c <= cap+1e-10], default=-np.inf)
    for i in range(len(costs)):
        for j in range(i):
            d = costs[i]-costs[j]
            if abs(d) <= 1e-10: continue
            weight = (cap-costs[j])/d
            if 0 <= weight <= 1: best = max(best, float(accuracy[j]+weight*(accuracy[i]-accuracy[j])))
    return best if np.isfinite(best) else float('nan')


def inputs(states, values):
    require(len(states) == len(values), 'Mismatched causal inputs')
    result = []
    for state, row in zip(states, values):
        p = np.array([row[a]['probability'] for a in ACTION_IDS])
        g = np.array([row[a]['action_tokens']/1024 for a in ACTION_IDS])
        s = np.array([row[a]['submitted_tokens']/1024 for a in ACTION_IDS])
        require(np.isfinite(np.r_[p, g, s]).all() and (g > 0).all() and (s > 0).all(), 'Invalid prior')
        result.append(np.r_[numeric(state), p, p-p[0], np.log1p(g), np.log1p(s)])
    return np.asarray(result)


def prior_targets(values):
    out = np.empty((len(values), len(ACTION_IDS), 3))
    for i, row in enumerate(values):
        p0 = row['STOP']['probability']
        for j, a in enumerate(ACTION_IDS):
            v = row[a]
            out[i, j] = [v['probability'] if j == 0 else v['probability']-p0,
                np.log1p(v['action_tokens']/1024), np.log1p(v['submitted_tokens']/1024)]
    return out


def tree_predict(tree, x):
    if 'value' in tree: return np.tile(tree['value'], (len(x), 1))
    mask = x[:, tree['feature']] <= tree['threshold']
    y = np.empty((len(x), 3))
    if mask.any(): y[mask] = tree_predict(tree['left'], x[mask])
    if (~mask).any(): y[~mask] = tree_predict(tree['right'], x[~mask])
    return y


def fit_tree(x, y, w, depth=2, minimum=24, ridge=10.):
    def leaf(ids):
        return (w[ids, None]*y[ids]).sum(0)/(w[ids].sum()+ridge)
    def score(ids):
        return np.square((w[ids, None]*y[ids]).sum(0)).dot([1., .1, .1])/(w[ids].sum()+ridge)
    def node(ids, level):
        best = None; gain = 0.; base = score(ids)
        if level:
            for k in range(x.shape[1]):
                for t in np.unique(np.quantile(x[ids, k], (.2, .4, .6, .8))):
                    left = ids[x[ids, k] <= t]; right = ids[x[ids, k] > t]
                    if min(len(left), len(right)) < minimum: continue
                    delta = score(left)+score(right)-base
                    if delta > gain+1e-12: best = k, float(t), left, right; gain = delta
        if best is None: return {'value': leaf(ids).tolist()}
        k, t, left, right = best
        return dict(feature=k, threshold=t, left=node(left, level-1), right=node(right, level-1))
    return node(np.arange(len(x)), depth)


def fit(items, values, kind, old_count=640):
    require(kind in KINDS and len(items) == len(values) and len(items) > old_count,
        'Require old fitting data plus new question-held-out fitting data')
    x = inputs([r['state'] for r in items], values); mean = x.mean(0); scale = x.std(0)
    scale[scale < 1e-6] = 1.; x = np.clip((x-mean)/scale, -6, 6)
    baseline = prior_targets(values); weights = np.ones(len(items)); weights[:old_count] = .25
    heads = {}
    for j, a in enumerate(ACTION_IDS):
        ids = np.array([i for i, r in enumerate(items) if a in r['observed']])
        require(len(ids) >= 24, 'Too few actual labels')
        truth = np.array([items[i]['observed'][a] for i in ids]); truth = truth.copy()
        if j: truth[:, 0] -= np.array([items[i]['observed']['STOP'][0] for i in ids])
        truth[:, 1:] = np.log1p(truth[:, 1:])
        residual = truth-baseline[ids, j]
        xx, w = x[ids], weights[ids]
        if kind.startswith('ridge'):
            design = np.c_[np.ones(len(xx)), xx]; alpha = float(kind[5:])
            penalty = np.eye(design.shape[1])*alpha; penalty[0, 0] = 1.
            coef = np.linalg.solve(design.T@(w[:, None]*design)+penalty,
                design.T@(w[:, None]*residual))
            heads[a] = dict(coefficients=coef.tolist(), observed_labels=len(ids))
        else:
            bias = (w[:, None]*residual).sum(0)/(w.sum()+10.)
            current = np.tile(bias, (len(ids), 1)); trees = []
            for _ in range(40):
                tree = fit_tree(xx, residual-current, w)
                current += .05*tree_predict(tree, xx); trees.append(tree)
            heads[a] = dict(bias=bias.tolist(), learning_rate=.05, trees=trees, observed_labels=len(ids))
    return dict(schema='stop_relative_advantage_v1', kind=kind, mean=mean.tolist(), scale=scale.tolist(),
        heads=heads, old_question_weight=.25, input_fields='numeric18; prior p6; prior p-minus-stop6; log1p generated6; log1p submitted6',
        target='STOP success; each other action success minus STOP success; log1p full action generated/submitted tokens',
        stop_is_exact_zero_gain=True, input_contains_fresh_action_outcomes=False)


def predict(model, states, values):
    require(model['schema'] == 'stop_relative_advantage_v1', 'Wrong advantage head')
    x = np.clip((inputs(states, values)-model['mean'])/model['scale'], -6, 6)
    p = prior_targets(values)
    for j, a in enumerate(ACTION_IDS):
        head = model['heads'][a]
        if 'coefficients' in head: p[:, j] += np.c_[np.ones(len(x)), x]@np.array(head['coefficients'])
        else:
            p[:, j] += head['bias']
            for tree in head['trees']: p[:, j] += head['learning_rate']*tree_predict(tree, x)
    out = []
    for i, row in enumerate(values):
        base = float(np.clip(p[i, 0, 0], 0, 1)); r = {}
        for j, a in enumerate(ACTION_IDS):
            gain = 0. if j == 0 else float(np.clip(p[i, j, 0], -1, 1))
            # Ranking uses the direct contrast. Clipped marginal probabilities
            # are descriptive and are never differenced to recover this gain.
            r[a] = dict(row[a], probability=float(np.clip(base+gain, 0, 1)), gain_over_stop=gain,
                prior_stop_probability=float(row['STOP']['probability']),
                action_tokens=float(np.clip(np.expm1(np.clip(p[i, j, 1], 0, 4))*1024, 1, 4096+SPECS[a][1])),
                submitted_tokens=float(np.clip(np.expm1(np.clip(p[i, j, 2], 0, 5))*1024, 1, 32768)))
        out.append(r)
    return out
