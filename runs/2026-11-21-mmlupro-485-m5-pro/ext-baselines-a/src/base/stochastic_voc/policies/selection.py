"""Interchangeable action selectors. Inputs are already cost-adjusted Q values.

No gold outcomes, model calls, cost subtraction, or per-state normalization.
Ordering follows the supplied feasible sequence, matching Python max ties.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import random
from statistics import median
from typing import Mapping, Sequence

from voc_controller.state import ACTIONS


@dataclass(frozen=True)
class Decision:
    action: str
    probabilities: dict[str, float]
    q_values: dict[str, float | None]
    temperature: float | None
    entropy: float
    rng_state_id: str
    policy: str
    diagnostics: dict

    def to_dict(self):
        return asdict(self)


def _actions(feasible):
    actions = list(feasible)
    if not actions or len(set(actions)) != len(actions) or set(actions) - set(ACTIONS):
        raise ValueError('Feasible actions must be nonempty, unique and in the original action space')
    return actions


def _finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    if positive and value <= 0:
        raise ValueError(f'{name} must be positive')
    return float(value)


def _entropy(probabilities):
    return -math.fsum(p * math.log(p) for p in probabilities.values() if p > 0)


def _softmax(q, actions, temperature, reference=None):
    if temperature == 0:
        best = max(actions, key=q.__getitem__)
        return {a: float(a == best) for a in actions}
    maximum = max(q[a] for a in actions)
    # Subtract before dividing: extreme finite Q values may produce -inf,
    # which correctly has exp(-inf)=0 rather than exp(+inf) or NaN.
    log_weights = {a: (q[a] - maximum) / temperature for a in actions}
    if reference is not None:
        for a in actions:
            weight = reference.get(a, 0.)
            _finite(weight, 'reference mass')
            if weight < 0:
                raise ValueError('Reference masses cannot be negative')
            log_weights[a] = log_weights[a] + math.log(weight) if weight else -math.inf
    largest = max(log_weights.values())
    if not math.isfinite(largest):
        raise ValueError('Reference has no positive mass on numerically supported feasible actions')
    weights = {a: math.exp(v-largest) for a, v in log_weights.items()}
    total = math.fsum(weights.values())
    return {a: value/total for a, value in weights.items()}


class ActionPolicy:
    name = 'abstract'

    def distribution(self, q_values, feasible_actions):
        raise NotImplementedError

    def select_action(self, state, q_values, feasible_actions, rng):
        actions = _actions(feasible_actions)
        if not isinstance(rng, random.Random):
            raise TypeError('Use an explicit random.Random instance, never global RNG state')
        identifier = hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()[:24]
        if any(a not in q_values for a in actions):
            raise ValueError('Every feasible action requires a Q value; do not silently drop actions')
        invalid = [a for a in actions if isinstance(q_values[a], bool) or
                   not isinstance(q_values[a], (int, float)) or not math.isfinite(q_values[a])]
        q = {a: None if a in invalid else float(q_values[a]) for a in actions}
        if invalid:
            if 'STOP' not in actions:
                raise ValueError('Nonfinite Q values and no permitted STOP fallback')
            probabilities = {a: float(a == 'STOP') for a in actions}
            return Decision('STOP', probabilities, q, None, 0., identifier, self.name,
                            {'fallback': 'nonfinite_q', 'invalid_actions': invalid})
        probabilities, temperature, diagnostics = self.distribution(q, actions)
        if set(probabilities) != set(actions) or any(not math.isfinite(v) or v < 0 for v in probabilities.values()):
            raise ValueError('Malformed policy distribution')
        if not math.isclose(math.fsum(probabilities.values()), 1., abs_tol=1e-12):
            raise ValueError('Probabilities must sum to one')
        support = [a for a in actions if probabilities[a] > 0]
        if len(support) == 1:
            selected = support[0]  # Greedy never consumes RNG state.
        else:
            u, cumulative = rng.random(), 0.
            selected = support[-1]
            for a in actions:
                cumulative += probabilities[a]
                if u < cumulative:
                    selected = a
                    break
        ordered = sorted(actions, key=q.__getitem__, reverse=True)
        margin = q[ordered[0]]-q[ordered[1]] if len(ordered)>1 else None
        gap = max(q.values())-q[selected]
        return Decision(selected, probabilities, q, temperature, _entropy(probabilities), identifier,
                        self.name, {**diagnostics, 'top_two_margin': margin if margin is None or math.isfinite(margin) else None,
                                    'selected_q_gap': gap if math.isfinite(gap) else None,
                                    'gap_overflow': not math.isfinite(gap) or (margin is not None and not math.isfinite(margin)),
                                    'stop_feasible': 'STOP' in actions})


class Greedy(ActionPolicy):
    name = 'greedy'

    def distribution(self, q, actions):
        return _softmax(q, actions, 0.), 0., {'tie_break': 'first feasible action'}


class Uniform(ActionPolicy):
    name = 'uniform'

    def distribution(self, q, actions):
        return {a: 1./len(actions) for a in actions}, None, {}


class EpsilonGreedy(ActionPolicy):
    name = 'epsilon_greedy'

    def __init__(self, epsilon):
        self.epsilon = _finite(epsilon, 'epsilon')
        if not 0 <= self.epsilon <= 1:
            raise ValueError('epsilon must be in [0,1]')

    def distribution(self, q, actions):
        best = max(actions, key=q.__getitem__)
        return {a: self.epsilon/len(actions)+(1-self.epsilon if a==best else 0.) for a in actions}, None, {'epsilon':self.epsilon}


class Softmax(ActionPolicy):
    name = 'softmax'

    def __init__(self, temperature):
        self.temperature = _finite(temperature, 'temperature')
        if self.temperature < 0:
            raise ValueError('temperature cannot be negative')

    def distribution(self, q, actions):
        return _softmax(q, actions, self.temperature), self.temperature, {}


class TopKSoftmax(Softmax):
    name = 'top_k_softmax'

    def __init__(self, temperature, k):
        super().__init__(temperature)
        if type(k) is not int or not 1 <= k <= len(ACTIONS):
            raise ValueError('k must be an integer from 1 to 4')
        self.k = k

    def distribution(self, q, actions):
        top = sorted(actions, key=q.__getitem__, reverse=True)[:self.k]
        values = _softmax(q, top, self.temperature)
        return {a: values.get(a, 0.) for a in actions}, self.temperature, {'k':self.k, 'support':top}


class MarginAdaptiveSoftmax(ActionPolicy):
    name = 'margin_adaptive'

    def __init__(self, sigma_q, alpha, t_min, t_max, epsilon=1e-12):
        self.sigma_q = _finite(sigma_q, 'sigma_q', positive=True)
        self.alpha = _finite(alpha, 'alpha', positive=True)
        self.t_min = _finite(t_min, 't_min', positive=True)
        self.t_max = _finite(t_max, 't_max', positive=True)
        self.epsilon = _finite(epsilon, 'margin epsilon', positive=True)
        if self.t_min > self.t_max:
            raise ValueError('t_min exceeds t_max')

    def distribution(self, q, actions):
        values = sorted((q[a] for a in actions), reverse=True)
        margin = values[0]-values[1] if len(values)>1 else math.inf
        temperature = min(self.t_max, max(self.t_min, self.alpha*self.sigma_q/(margin+self.epsilon)))
        return _softmax(q, actions, temperature), temperature, {'sigma_q':self.sigma_q, 'alpha':self.alpha,
                't_min':self.t_min, 't_max':self.t_max, 'margin_epsilon':self.epsilon}


class ReferenceSoftmax(Softmax):
    name = 'reference_softmax'

    def __init__(self, temperature, reference=None, reference_provenance='uniform feasible actions'):
        super().__init__(temperature)
        self.reference = dict(reference) if reference is not None else None
        self.reference_provenance = reference_provenance
        if self.reference is not None:
            if set(self.reference)-set(ACTIONS):
                raise ValueError('Unknown reference action')
            for v in self.reference.values():
                if _finite(v, 'reference mass') <= 0:
                    raise ValueError('Use a strictly positive smoothed reference')
            if set(self.reference)!=set(ACTIONS):
                raise ValueError('Smoothed reference must retain all four actions, including STOP')

    def distribution(self, q, actions):
        return _softmax(q, actions, self.temperature, self.reference), self.temperature, {
            'reference':self.reference, 'reference_provenance':self.reference_provenance}


def make_policy(config):
    spec = dict(config)
    kind = spec.pop('kind')
    constructors = {'greedy':Greedy, 'uniform':Uniform, 'epsilon_greedy':EpsilonGreedy,
                    'softmax':Softmax, 'top_k_softmax':TopKSoftmax,
                    'margin_adaptive':MarginAdaptiveSoftmax, 'reference_softmax':ReferenceSoftmax}
    if kind not in constructors:
        raise ValueError(f'Unknown policy: {kind}')
    return constructors[kind](**spec)


def robust_q_scale(validation_q, *, partition):
    if partition != 'validation':
        raise ValueError('Temperature scale must be estimated from validation states only')
    values = sorted(_finite(v,'validation Q') for row in validation_q for v in row.values())
    if not values:
        raise ValueError('No validation Q values')
    def percentile(p):
        index=(len(values)-1)*p;low=math.floor(index);high=math.ceil(index)
        return values[low]+(values[high]-values[low])*(index-low)
    scale=(percentile(.75)-percentile(.25))/1.3489795003921634
    method='pooled validation Q IQR / 1.3489795003921634'
    if scale<=1e-12:
        scale=1.482602218505602*median(abs(v-median(values)) for v in values)
        method='pooled validation Q MAD * 1.482602218505602'
    if scale<=1e-12:
        scale=max(values)-min(values)
        method='validation Q range fallback'
    if scale<=1e-12:
        scale=1.;method='constant Q fallback 1.0; all actions tied'
    return scale, {'method':method,'partition':partition,'values':len(values),'per_state_normalization':False}


def match_entropy_temperature(validation_q, target_entropy, *, sigma_q, partition):
    if partition!='validation':
        raise ValueError('Entropy matching is validation-only')
    if not validation_q:
        raise ValueError('No validation states')
    _finite(sigma_q,'sigma_q',positive=True)
    def mean_entropy(t):
        return math.fsum(_entropy(_softmax(q,list(q),t)) for q in validation_q)/len(validation_q)
    maximum=math.fsum(math.log(len(q)) for q in validation_q)/len(validation_q)
    if not 0 <= target_entropy <= maximum+1e-10:
        raise ValueError('Unattainable target entropy')
    if target_entropy==0:
        return 0., {'target_entropy':0.,'achieved_entropy':0.,'absolute_error':0.,'partition':partition}
    low,high=0.,sigma_q
    while mean_entropy(high)<target_entropy-1e-10 and high<sigma_q*1e12:
        high*=2
    for _ in range(90):
        middle=(low+high)/2
        if mean_entropy(middle)<target_entropy:low=middle
        else:high=middle
    temperature=(low+high)/2
    achieved=mean_entropy(temperature)
    return temperature, {'target_entropy':target_entropy,'achieved_entropy':achieved,
                          'absolute_error':abs(achieved-target_entropy),'partition':partition}
