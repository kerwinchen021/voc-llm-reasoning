"""Candidate action variants for a cost-aware VERIFY gate."""

import time

import numpy as np

from stochastic_voc.cost_prediction import predict_cost
from voc_controller.actions import execute
from voc_controller.state import ACTIONS, features, verification


FULL = {action: (action, 512, 0) for action in ACTIONS}
SHORT = {'STOP_SHORT': ('STOP', 512, 32), 'VERIFY64': ('VERIFY', 64, 32),
         'VERIFY192': ('VERIFY', 192, 32)}
VARIANTS = {**FULL, **SHORT}
ORDER = tuple(VARIANTS)


def feasible(allowed):
    return [name for name, (action, _, _) in VARIANTS.items() if action in allowed]


def run_variant(backend, state, variant, seed):
    action, step, compact = VARIANTS[variant]
    row = execute(backend, state, action, step, 4096, seed, ACTIONS, compact_budget=compact)
    row['variant'] = variant
    return row


def state_vector(state, allowed, original):
    greedy, _, predictions, _ = original.predict(state, allowed)
    raw = features(state)
    claim = verification(state.text)
    stop = predictions['STOP']['mean']
    prior = [value for a in ACTIONS[1:] for value in (
        (predictions[a]['mean'] - stop, predictions[a]['std']) if a in allowed else (0., 0.))]
    enriched = raw + [
        float(claim is not None and claim['valid']),
        float(state.finish_reason == 'think_end'),
        float('\\boxed{' in state.text),
        *prior, *(float(greedy == a) for a in ACTIONS)]
    return np.asarray(enriched), greedy


def predict(model, state, allowed, original):
    x, greedy = state_vector(state, allowed, original)
    z = np.r_[1., (x - model['mean']) / model['scale']]
    variants = feasible(allowed)
    increase = {v: float(np.clip(z @ model['gain'][v], -1., 1.)) for v in variants}
    cost_row = dict(state=state.to_dict(), features=features(state), eligible=allowed)
    prefix = len(state.reasoning)
    costs = {}
    for v in variants:
        if v in SHORT:
            head = model['short_cost'][v]
            mean = np.expm1(min(12., float(z @ head['coef']))) * head['smear'] + head['smear'] - 1.
            costs[v] = prefix + float(np.clip(mean, 0., state.remaining))
        else:
            costs[v] = prefix + predict_cost(model['full_cost'], cost_row, v)
    return increase, costs, greedy


def select(gain, cost, greedy, recipe):
    """Optimize quality and estimated tokens with an explicit verification threshold."""
    if recipe['kind'] == 'fixed':
        return recipe['variant'] if recipe['variant'] in gain else recipe['fallback']
    if recipe['kind'] == 'greedy':
        return greedy
    price, margin = recipe['price'], recipe['margin']
    return max(gain, key=lambda v: gain[v] - price * cost[v] / 1024.
               - (margin if VARIANTS[v][0] == 'VERIFY' else 0.))


def decision(model, recipe, state, allowed, original):
    start = time.perf_counter()
    gain, cost, greedy = predict(model, state, allowed, original)
    choice = select(gain, cost, greedy, recipe)
    return dict(action=VARIANTS[choice][0], variant=choice,
                predicted_selected_full_tokens=cost[choice], expected_gain_vs_original=gain[choice],
                gain_predictions=gain, token_predictions=cost, controller_s=time.perf_counter() - start)
