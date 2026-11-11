"""Causal batch-cost calibration, kept separate from frozen published studies.

These features are functions of pre-action value predictions and action IDs.
Continuation/finalization lengths below are bounded proxies, never future tokens.
Action-dependent features invalidate the old componentwise pruning rule.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls

from scripts.audit_compare_study import require
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, RESOURCE_FIELDS, SPECS

TAIL_FIELDS = (*RESOURCE_FIELDS,
    'top_two_generated_tokens_k', 'generated_std_k', 'generated_tail_gap_k',
    'max_continuation_proxy_k', 'mean_continuation_proxy_k',
    'max_finalization_proxy_k', 'mean_finalization_proxy_k',
    'restart_fraction', 'long_continue_fraction', 'stop_fraction',
    'stop_restart_interaction', 'short_long_interaction')
TARGETS = ('action_wall_seconds', 'action_mean_latency_seconds')


def features(values, plans, family='tail'):
    """Vectorized full-batch features for plans of shape[plans, requests]."""
    require(family in ('legacy', 'tail'), 'Unknown physical-cost feature family')
    plans = np.asarray(plans)
    require(plans.ndim == 2 and plans.shape[1] == len(values) and 0 < len(values) <= 8
        and plans.dtype.kind in 'iu' and plans.size > 0
        and plans.min() >= 0 and plans.max() < len(ACTION_IDS), 'Invalid batch plans')
    selected = {}
    for name in ('action_tokens', 'submitted_tokens', 'inference_calls', 'tool_calls'):
        table = np.array([[v[a][name] for a in ACTION_IDS] for v in values], float)
        require(np.isfinite(table).all() and (table >= 0).all(), 'Invalid causal cost predictions')
        selected[name] = table[np.arange(len(values))[None, :], plans]
    g = selected['action_tokens']/1024
    submitted = selected['submitted_tokens']/1024
    columns = [np.ones(len(plans)), g.mean(1), g.max(1), submitted.mean(1),
        submitted.max(1), selected['inference_calls'].mean(1), selected['tool_calls'].mean(1)]
    if family == 'tail':
        budgets = np.array([SPECS[a][1] for a in ACTION_IDS])[plans]/1024
        # Preserve at least one predicted finalization token for each request.
        continuation = np.minimum(budgets, np.maximum(0., g-1/1024))
        finalization = np.maximum(1/1024, g-continuation)
        restart = (plans == ACTION_IDS.index('RESTART512')).mean(1)
        long = (plans == ACTION_IDS.index('CONTINUE1536')).mean(1)
        stop = (plans == ACTION_IDS.index('STOP')).mean(1)
        short = (plans == ACTION_IDS.index('CONTINUE128')).mean(1)
        columns += [np.sort(g, axis=1)[:, -min(2, len(values)):].mean(1), g.std(1),
            g.max(1)-g.mean(1), continuation.max(1), continuation.mean(1),
            finalization.max(1), finalization.mean(1), restart, long, stop,
            stop*restart, short*long]
    return np.array(columns).T


def batch_arrays(batches, predictions, family):
    xs, ys = [], []
    for b in batches:
        ids = [q['state']['problem_id'] for q in b['queries']]
        require(len(set(ids)) == len(ids), 'Duplicate question in a resource batch')
        plans = np.array([[ACTION_IDS.index(q['decision']['action_id']) for q in b['queries']]])
        xs.append(features([predictions[i] for i in ids], plans, family)[0])
        ys.append([b['action_wall_seconds'], np.mean([q['latency_seconds'] for q in b['queries']])])
    x, y = np.array(xs), np.array(ys)
    require(np.isfinite(y).all() and (y > 0).all(), 'Invalid measured resource targets')
    return x, y


def reference_indices(batches):
    refs = {}
    for i, b in enumerate(batches):
        if b['kind'] == 'uniform' and b['target_action_id'] == REFERENCE:
            key = (b['block_index'], b['repeat'])
            require(key not in refs, 'Duplicate paired resource reference')
            refs[key] = i
    out = []
    for b in batches:
        key = b['block_index'], b['repeat']
        require(key in refs, 'Missing same-block same-repeat resource reference')
        ref = batches[refs[key]]
        require([q['state']['problem_id'] for q in b['queries']] ==
            [q['state']['problem_id'] for q in ref['queries']], 'Resource question membership differs')
        out.append(refs[key])
    return np.array(out, int)


def fit(batches, predictions, family='tail', paired=True, alpha=1.):
    require(np.isfinite(alpha) and alpha > 0, 'Invalid resource ridge penalty')
    x, y = batch_arrays(batches, predictions, family)
    require(len(x) > x.shape[1], 'Too few physical resource contexts')
    if paired:
        refs = reference_indices(batches)
        anchors = np.unique(refs)
        x, y = (np.r_[z-z[refs], .25*z[anchors]] for z in (x, y))
    penalty = np.sqrt(alpha)*np.eye(x.shape[1]); penalty[0, 0] = 0.
    heads = {name: nnls(np.r_[x, penalty], np.r_[y[:, j], np.zeros(x.shape[1])],
        maxiter=10000)[0].tolist() for j, name in enumerate(TARGETS)}
    return {'schema': 'batch_tail_cost_v1', 'feature_family': family,
        'feature_fields': list(TAIL_FIELDS if family == 'tail' else RESOURCE_FIELDS),
        'paired_training': bool(paired), 'alpha': float(alpha), 'heads': heads,
        'old_componentwise_pruning_valid': False,
        'scope': 'Predicted remaining batch allocation and mean latency. Prefix, feature, '
            'planning, queue and persistence overhead must be charged separately. No accuracy or cost guarantee.'}


def predict(model, values, plans):
    expected = TAIL_FIELDS if model['feature_family'] == 'tail' else RESOURCE_FIELDS
    require(model['schema'] == 'batch_tail_cost_v1' and model['feature_fields'] == list(expected),
        'Changed physical-cost feature schema')
    x = features(values, plans, model['feature_family'])
    heads = np.array([model['heads'][k] for k in TARGETS], float).T
    require(heads.shape == (x.shape[1], 2) and np.isfinite(heads).all() and (heads >= 0).all(),
        'Invalid physical-cost model weights')
    result = np.maximum(.001, x@heads)
    result[:, 1] = np.minimum(result[:, 1], result[:, 0])
    return result
