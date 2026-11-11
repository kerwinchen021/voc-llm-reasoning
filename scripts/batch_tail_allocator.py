"""Bounded CPU allocation with a quality floor and physical batch-cost model.

Old token-dominance pruning is deliberately not used: it is not valid for the
action interactions and dispersion features in the new cost model. Larger
batches use a deterministic beam, so global optimality is not claimed.
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import time
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.batch_tail_cost import predict as resource_predict
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, available
from scripts.joint_confidence_value_v3 import predict as value_predict


def load_models(value_path, cost_path):
    """Reject a cost calibration paired with a different action-value model."""
    value_path, cost_path = Path(value_path), Path(cost_path)
    cost = json.loads(cost_path.read_text())
    require(cost.get('value_model_sha256') == digest(value_path),
        'Physical-cost calibration belongs to a different value model')
    value = json.loads(value_path.read_text())
    require(cost.get('schema') == 'batch_tail_cost_v1', 'Unknown physical-cost calibration')
    return value, cost


def score_plans(cost_model, values, plans, radii, quality_risk, references):
    p = np.array([[v[a]['probability'] for a in ACTION_IDS] for v in values])
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), 'Invalid success probabilities')
    radius = np.array([[0. if j == r else radii.get(a, 0.)
        for j, a in enumerate(ACTION_IDS)] for r in references], float)
    require(np.isfinite(radius).all() and (radius >= 0).all(), 'Invalid quality uncertainty')
    success = p[np.arange(len(values))[None, :], plans].mean(1)
    lower = success-quality_risk*radius[np.arange(len(values))[None, :], plans].mean(1)
    return success, lower, resource_predict(cost_model, values, plans)


def candidate_plans(allowed, references, evaluate, base_resources, beam_width=256):
    require(type(beam_width) is int and beam_width >= 64, 'Beam must retain a useful action set')
    if len(allowed) <= 3:
        return np.array(list(product(*allowed)), np.int8), True
    reference = np.array(references, np.int8)
    seeds = [reference]
    for action in range(len(ACTION_IDS)):
        seeds.append(np.array([action if action in row else ref
            for row, ref in zip(allowed, references)], np.int8))
    seeds = np.unique(seeds, axis=0)
    beam = seeds
    for position, actions in enumerate(allowed):
        expanded = np.repeat(beam, len(actions), axis=0)
        expanded[:, position] = np.tile(actions, len(beam))
        plans = np.unique(np.r_[expanded, seeds], axis=0)
        _, lower, resources = evaluate(plans)
        normalized = resources/np.maximum(base_resources, .001)
        ranks = []
        # Always preserve baseline/uniform plans, independent of learned scores.
        for seed in seeds:
            ranks.append(int(np.flatnonzero((plans == seed).all(1))[0]))
        ranks += [int(np.argmin(normalized[:, j])) for j in (0, 1)]
        ranks.append(int(np.argmax(lower)))
        for price in (0., .025, .05, .1, .2, .4, .8, 1.6):
            for money_weight in (0., .5, 1.):
                score = lower-price*(money_weight*normalized[:, 0]+(1-money_weight)*normalized[:, 1])
                ranks.extend(np.argsort(-score, kind='stable')[:8].tolist())
        kept = list(dict.fromkeys(ranks))[:beam_width]
        beam = plans[kept]
    return np.unique(np.r_[beam, seeds], axis=0), False


def plan(values, states, cost_model, *, gpu_rate, radii=None, quality_risk=.1,
         resource_risk=.25, cost_ratio=1., latency_ratio=1., quality_tolerance=0.,
         prefix_seconds=0., feature_seconds=0., controller_reserve_seconds=.25,
         beam_width=256):
    started = time.perf_counter()
    require(len(values) == len(states) and 0 < len(states) <= 8, 'Invalid causal batch')
    params = np.array([gpu_rate, quality_risk, cost_ratio, latency_ratio,
        quality_tolerance, prefix_seconds, feature_seconds, controller_reserve_seconds, resource_risk], float)
    require(np.isfinite(params).all() and gpu_rate > 0 and cost_ratio > 0 and latency_ratio > 0
        and (params[[1, 4, 5, 6, 7, 8]] >= 0).all(), 'Invalid prediction constraints')
    radii = radii or {}
    allowed = [[ACTION_IDS.index(a) for a in available(s)] for s in states]
    require(all(row for row in allowed), 'No eligible action')
    references = [ACTION_IDS.index(REFERENCE) if ACTION_IDS.index(REFERENCE) in row
        else ACTION_IDS.index('STOP') for row in allowed]
    evaluate = lambda ps: score_plans(cost_model, values, ps, radii, quality_risk, references)
    ref_success, _, ref_remaining = evaluate(np.array([references], np.int8))
    base = ref_remaining[0]+prefix_seconds
    plans, exact = candidate_plans(allowed, references, evaluate, base, beam_width)
    success, lower, remaining = evaluate(plans)
    overhead = prefix_seconds+feature_seconds+controller_reserve_seconds
    full = remaining+overhead
    caps = base*np.array([cost_ratio, latency_ratio])
    quality_floor = float(ref_success[0]-quality_tolerance)
    empirical = cost_model.get('difference_error_radius_seconds', {})
    buffer = np.array([empirical.get(k, 0.) for k in ('wall', 'latency')], float)
    require(np.isfinite(buffer).all() and (buffer >= 0).all(), 'Invalid empirical resource error buffer')
    feasible = (full+resource_risk*buffer <= caps+1e-10).all(1) & (lower >= quality_floor-1e-12)
    choices = np.flatnonzero(feasible)
    fallback = len(choices) == 0
    if fallback:
        chosen = int(np.flatnonzero((plans == references).all(1))[0])
    else:
        combined = (full[choices]/np.maximum(base, .001)).sum(1)
        order = np.lexsort((-lower[choices], full[choices, 1], combined))
        chosen = int(choices[order[0]])
    seconds, latency = map(float, full[chosen])
    metadata = {'policy': 'tail_cost_quality_floor_v1', 'search_exact': exact,
        'candidate_plans': len(plans), 'beam_width': beam_width, 'old_dominance_pruning_used': False,
        'fallback': fallback, 'predicted_constraints_feasible': bool(feasible[chosen]),
        'fallback_may_exceed_requested_caps': bool(fallback and not feasible[chosen]),
        'reference_actions': [ACTION_IDS[i] for i in references],
        'reference_predicted_accuracy': float(ref_success[0]), 'predicted_accuracy': float(success[chosen]),
        'risk_adjusted_predicted_accuracy': float(lower[chosen]), 'predicted_quality_floor': quality_floor,
        'quality_risk': quality_risk, 'resource_risk': resource_risk,
        'empirical_resource_buffer_seconds': (resource_risk*buffer).tolist(),
        'quality_tolerance': quality_tolerance, 'predicted_batch_wall_cap_seconds': float(caps[0]),
        'predicted_mean_latency_cap_seconds': float(caps[1]), 'known_prefix_seconds': prefix_seconds,
        'paid_feature_seconds': feature_seconds, 'controller_reserve_seconds': controller_reserve_seconds,
        'planning_wall_seconds': time.perf_counter()-started,
        'scope': 'Quality/resource constraints hold only in predictions. Bounded search may miss better '
            'plans. Actual full paid overhead, accuracy and allocated GPU time require fresh measurement.'}
    return [ACTION_IDS[i] for i in plans[chosen]], {
        'batch_seconds': seconds, 'mean_latency_seconds': latency,
        'gpu_usd_per_query': seconds*gpu_rate/3600/len(states)}, metadata


def choose(value_model, cost_model, states, embeddings, **options):
    require(len(states) == len(embeddings), 'Causal feature count differs')
    values = [value_predict(value_model, s.to_dict(), e) for s, e in zip(states, embeddings)]
    actions, resources, metadata = plan(values, states, cost_model,
        gpu_rate=value_model['gpu_usd_per_hour'], radii=value_model.get('gain_error_radius', {}), **options)
    return actions, values, resources, metadata
