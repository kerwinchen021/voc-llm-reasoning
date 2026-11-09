"""Paired correctness/cost heads with causal text features and baseline fallback.

Only saved states and training/calibration action outcomes enter fitting. JSON
artifacts contain vocabulary, IDF, scaling and coefficients; no pickle loading.
Validation residuals are diagnostics and risk penalties, not coverage guarantees.
"""
from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np

from .state import ACTIONS, FEATURES, State, features


EXTRA = ('fraction_marker', 'unfinished_equation', 'revision', 'question_total', 'question_each',
         'question_difference', 'question_rate', 'question_fraction', 'question_time')


def numeric_features(state, family):
    values = features(state)
    if family == 'counts':
        return values
    question, text = state.question.lower(), state.text.lower()
    return values + [int('/' in text or '\\frac' in text),
                     int(bool(re.search(r'=\s*$', text))),
                     int(any(w in text for w in ('wait', 'mistake', 'alternatively', 'reconsider'))),
                     int(any(w in question for w in ('total', 'together', 'altogether'))),
                     int(any(w in question for w in ('each', 'every', 'per '))),
                     int(any(w in question for w in ('more', 'less', 'remain', 'left'))),
                     int(any(w in question for w in ('speed', 'rate', 'per hour', 'per day'))),
                     int(any(w in question for w in ('half', 'third', 'fraction', 'percent', '%'))),
                     int(any(w in question for w in ('hour', 'minute', 'day', 'week', 'year')))]


def terms(state):
    result = []
    for channel, text in [('q', state.question), ('r', state.text)]:
        tokens = re.findall(r'(?u)\b\w\w+\b', re.sub(r'\d+(?:\.\d+)?', ' num ', text.lower()))
        result.extend(channel+':'+t for t in tokens)
        result.extend(channel+':'+a+'_'+b for a, b in zip(tokens, tokens[1:]))
    return Counter(result)


def fit_encoder(states, family):
    numeric = np.asarray([numeric_features(s, family) for s in states])
    encoder = {'family': family, 'numeric_names': list(FEATURES)+(list(EXTRA) if family == 'text' else []),
               'mean': numeric.mean(axis=0).tolist(),
               'scale': np.where(numeric.std(axis=0) < 1e-6, 1., numeric.std(axis=0)).tolist(),
               'vocabulary': [], 'idf': [], 'text_scale': 3.}
    if family == 'text':
        counts = Counter(t for s in states for t in terms(s))
        vocabulary = sorted((t for t in counts if counts[t] >= 2), key=lambda t: (-counts[t], t))[:512]
        encoder['vocabulary'] = vocabulary
        encoder['idf'] = [math.log((len(states)+1)/(counts[t]+1))+1 for t in vocabulary]
    return encoder


def encode(state, encoder):
    numeric = np.asarray(numeric_features(state, encoder['family']))
    vector = np.clip((numeric-np.asarray(encoder['mean']))/np.asarray(encoder['scale']), -6., 6.)
    if encoder['vocabulary']:
        counts = terms(state)
        text = np.asarray([(1+math.log(counts[t]))*idf if counts[t] else 0.
                           for t, idf in zip(encoder['vocabulary'], encoder['idf'])])
        norm = np.linalg.norm(text)
        if norm:
            text *= encoder['text_scale']/norm
        vector = np.concatenate((vector, text))
    return vector


def ridge(x, y, alpha, weight):
    """Weighted ridge in the small problem-space dual, with unpenalized intercept."""
    weight = np.asarray(weight, dtype=float)
    mx = np.average(x, axis=0, weights=weight)
    my = np.average(y, axis=0, weights=weight)
    xc, yc = (x-mx)*np.sqrt(weight)[:, None], (y-my)*np.sqrt(weight)[:, None]
    coefficients = xc.T @ np.linalg.solve(xc @ xc.T + alpha*np.eye(len(x)), yc)
    intercept = my-mx @ coefficients
    return {'coef': coefficients.T.tolist(), 'intercept': intercept.tolist()}


def predict_head(head, x):
    return np.asarray(head['coef']) @ x + np.asarray(head['intercept'])


class GainCostController:
    def __init__(self, artifact):
        self.artifact = artifact
        self.encoder = artifact['encoder']
        if artifact['family'] not in ('gain_cost_v1', 'confidence_v1'):
            raise ValueError('Unknown gain/cost artifact')
        if self.encoder['family'] not in ('counts', 'text'):
            raise ValueError('Unknown feature family')
        expected = list(FEATURES)+(list(EXTRA) if self.encoder['family'] == 'text' else [])
        if self.encoder['numeric_names'] != expected:
            raise ValueError('Feature semantics changed; refit this prototype')
        width = len(self.encoder['mean'])+len(self.encoder['vocabulary'])
        for head in artifact['heads'].values():
            if np.asarray(head['coef']).shape != (2, width) or not np.isfinite(head['coef']).all():
                raise ValueError('Malformed or nonfinite gain/cost coefficients')

    def predictions(self, state, allowed):
        x = encode(state, self.encoder)
        p0, c0 = predict_head(self.artifact['heads']['STOP'], x)
        output = {}
        for action in allowed:
            if action not in self.artifact['heads']:
                continue
            dp, dc = (0., 0.) if action == 'STOP' else predict_head(self.artifact['heads'][action], x)
            probability, cost = float(np.clip(p0+dp, 0, 1)), float(max(0., c0+dc))
            mean = probability-self.artifact['penalty']*cost
            width = self.artifact.get('risk_width', {}).get(action, 0.)
            output[action] = {'mean': mean, 'probability': probability, 'tokens': cost*1024,
                              'std': width/1.96, 'lower': mean-width, 'upper': mean+width}
        return output

    def choose(self, state, allowed, conservative=True):
        prediction = self.predictions(state, allowed)
        if 'STOP' not in prediction:
            raise ValueError('STOP prediction required')
        if self.artifact['family'] == 'confidence_v1':
            action = 'STOP' if prediction['STOP']['probability'] >= self.artifact['threshold'] else 'CONTINUE'
            return (action if action in allowed else 'STOP'), prediction
        baseline = self.artifact['fallback']
        if baseline not in allowed or baseline not in prediction:
            baseline = 'STOP'
        if not conservative:
            return max(prediction, key=lambda a: prediction[a]['mean']), prediction
        scores = {a: p['mean']-prediction[baseline]['mean']-
                  self.artifact['risk_multiplier']*self.artifact.get('risk_width', {}).get(a, 0.)
                  for a, p in prediction.items() if a != baseline}
        candidates = [a for a, v in scores.items() if v > 1e-12]
        return (max(candidates, key=lambda a: scores[a]) if candidates else baseline), prediction


def fit_heads(items, family, alpha):
    fitting = [r for r in items if r['partition'] == 'train']
    states = [State.from_dict(r['state']) for r in fitting]
    encoder = fit_encoder(states, family)
    x = np.asarray([encode(s, encoder) for s in states])
    heads = {}
    for action in ACTIONS:
        selected = [i for i, r in enumerate(fitting) if action in r['observed']]
        if not selected or (action != 'STOP' and len(selected) < 3):
            continue
        target, weights = [], []
        for i in selected:
            row = fitting[i]
            p, c, n = row['observed'][action]
            if action != 'STOP':
                p -= row['observed']['STOP'][0]
                c -= row['observed']['STOP'][1]
            target.append([p, c])
            weights.append(n/(n+2.))
        heads[action] = ridge(x[selected], np.asarray(target), alpha, weights)
    return {'family': 'gain_cost_v1', 'encoder': encoder, 'heads': heads,
            'penalty': 0., 'risk_width': {}, 'risk_multiplier': 0., 'fallback': 'STOP'}


def observed_utility(item, action, penalty):
    p, c, _ = item['observed'][action]
    return p-penalty*c


def policy_metrics(model, items):
    actions = [model.choose(State.from_dict(r['state']), r['eligible'])[0] for r in items]
    return {'utility': sum(observed_utility(r, a, model.artifact['penalty']) for r, a in zip(items, actions))/len(items),
            'accuracy': sum(r['observed'][a][0] for r, a in zip(items, actions))/len(items),
            'action_tokens': sum(r['observed'][a][1]*1024 for r, a in zip(items, actions))/len(items),
            'action_counts': dict(Counter(actions))}


def calibrate(artifact, items, penalty, multiplier):
    """Validation-relative risk penalty, with best fixed-rule fallback."""
    artifact = {**artifact, 'penalty': penalty, 'risk_multiplier': multiplier}
    fallback = max(ACTIONS, key=lambda a: sum(observed_utility(r, a if a in r['eligible'] else 'STOP', penalty)
                                             for r in items)/len(items))
    artifact['fallback'] = fallback
    model = GainCostController(artifact)
    residuals = {a: [] for a in artifact['heads']}
    for row in items:
        prediction = model.predictions(State.from_dict(row['state']), row['eligible'])
        reference = fallback if fallback in prediction else 'STOP'
        for a in prediction:
            residuals[a].append(abs((prediction[a]['mean']-prediction[reference]['mean'])-
                                    (observed_utility(row, a, penalty)-observed_utility(row, reference, penalty))))
    # An uncalibrated rare action cannot challenge the baseline at deployment.
    artifact['heads'] = {a: h for a, h in artifact['heads'].items() if residuals[a]}
    if fallback not in artifact['heads']:
        artifact['fallback'] = 'STOP'
    artifact['risk_width'] = {a: sorted(v)[min(len(v)-1, math.ceil(.9*(len(v)+1))-1)]
                              for a, v in residuals.items() if v}
    return artifact
