from __future__ import annotations

import math
import random
from itertools import combinations

from .state import ACTIONS, FEATURES, VERIFICATION_PROTOCOL, features


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def quantile(values, level):
    ordered = sorted(values)
    return ordered[min(len(ordered)-1, max(0, math.ceil((len(ordered)+1)*level)-1))]


def load_controller(artifact):
    if artifact.get('family') in ('gain_cost_v1', 'confidence_v1'):
        from .gain_model import GainCostController
        return GainCostController(artifact)
    return Controller(artifact)


class Controller:
    """Problem-bootstrap ensemble of linear Q regressors with paired ranking loss.

    Validation residual quantiles widen ensemble uncertainty. These are empirical
    diagnostics, not a finite-sample coverage guarantee on noisy rollout targets.
    """
    def __init__(self, artifact):
        if artifact['feature_names'] != list(FEATURES):
            raise ValueError('Incompatible feature schema')
        self.artifact = artifact

    def vector(self, values):
        if len(values) != len(FEATURES) or not all(math.isfinite(v) for v in values):
            raise ValueError('Invalid causal features')
        return [1.] + [0. if name in self.artifact.get('disabled_features', []) else (v-m)/s
                       for name, v, m, s in zip(FEATURES, values, self.artifact['mean'], self.artifact['scale'])]

    def predict(self, values, allowed):
        x = self.vector(values)
        output = {}
        for action in allowed:
            if action not in self.artifact['trained_actions']:
                continue
            estimates = [dot(member[action], x) for member in self.artifact['members']]
            mean = sum(estimates)/len(estimates)
            sd = (sum((v-mean)**2 for v in estimates)/len(estimates))**0.5
            width = max(sd * 1.96, self.artifact['calibration'].get(action, 0.0))
            output[action] = {'mean': mean, 'std': sd, 'lower': mean-width, 'upper': mean+width}
        return output

    def advantages(self, values, allowed):
        """Paired action-minus-STOP predictions cancel shared value errors."""
        x = self.vector(values)
        result = {}
        for action in allowed:
            if action == 'STOP' or action not in self.artifact['trained_actions']:
                continue
            residual = self.artifact.get('advantage_calibration', {}).get(action)
            if residual is None:
                continue
            estimates = [dot(member[action], x)-dot(member['STOP'], x)
                         for member in self.artifact['members']]
            mean = sum(estimates)/len(estimates)
            sd = (sum((v-mean)**2 for v in estimates)/len(estimates))**0.5
            width = max(1.96*sd, residual)
            result[action] = {'mean': mean, 'std': sd, 'lower': mean-width, 'upper': mean+width}
        return result

    def choose(self, state, allowed, conservative=True):
        source = self.artifact.get('collection_manifest')
        protocol = source.get('verification_protocol', 1) if source else VERIFICATION_PROTOCOL
        values = features(state, protocol)
        prediction = self.predict(values, allowed)
        if 'STOP' not in prediction:
            raise ValueError('Controller requires a fitted STOP action')
        if not conservative:
            return max(prediction, key=lambda a: prediction[a]['mean']), prediction
        if 'advantage_calibration' in self.artifact:
            advantages = self.advantages(values, allowed)
            candidates = [a for a in advantages if advantages[a]['lower'] > 0]
            action = max(candidates, key=lambda a: advantages[a]['mean']) if candidates else 'STOP'
        else:
            # Compatibility with previously saved v1 artifacts.
            action = max(prediction, key=lambda a: prediction[a]['mean'])
            if action != 'STOP' and prediction[action]['lower'] <= prediction['STOP']['upper']:
                action = 'STOP'
        return action, prediction


def fit(items, *, epochs=300, ensemble=5, learning_rate=0.01, ranking_weight=0.2,
        seed=42, fixture_only=False, penalty=0.1, seconds_weight=0.0,
        no_budget=False, unpaired=False, exclude_actions=(), partial_training_labels=False):
    filtered = []
    rng = random.Random(seed)
    for row in items:
        q = {a: v for a, v in row['q'].items() if a not in exclude_actions}
        if not q or ('STOP' not in q and not (partial_training_labels and row['partition'] == 'train')):
            raise ValueError('Each state needs observed labels; full-supervision states must retain STOP')
        if unpaired and row['partition'] == 'train':
            action = rng.choice(list(q))
            q = {action: q[action]}
        filtered.append({**row, 'q': q})
    train = [r for r in filtered if r['partition'] == 'train']
    valid = [r for r in filtered if r['partition'] == 'validation']
    if not train or not valid:
        raise ValueError('Need both training and validation problems; collect more problems')
    train_questions = {' '.join(r['state']['question'].split()) for r in train}
    if train_questions & {' '.join(r['state']['question'].split()) for r in valid}:
        raise ValueError('Question leakage between training and validation')
    width = len(FEATURES)
    mean = [sum(r['features'][i] for r in train)/len(train) for i in range(width)]
    scale = [max(1e-6, (sum((r['features'][i]-mean[i])**2 for r in train)/len(train))**0.5) for i in range(width)]
    # Constant features must remain well-scaled for unseen values at deployment.
    scale = [1.0 if s < 1e-5 else s for s in scale]
    actions = [a for a in ACTIONS if any(a in r['q'] for r in train)]
    if 'STOP' not in actions or len(actions) < 2:
        raise ValueError('Need STOP and at least one non-STOP action in training')
    artifact = {'schema_version': 1, 'feature_names': list(FEATURES), 'mean': mean, 'scale': scale,
                'trained_actions': actions, 'members': [], 'calibration': {}, 'fixture_only': fixture_only,
                'penalty': penalty, 'seconds_weight': seconds_weight, 'seed': seed,
                'disabled_features': ['remaining_tokens'] if no_budget else [],
                'ablation': {'unpaired': unpaired, 'exclude_actions': list(exclude_actions)},
                'hyperparameters': {'epochs': epochs, 'ensemble': ensemble, 'learning_rate': learning_rate,
                                    'ranking_weight': ranking_weight},
                'training_questions': sorted(train_questions),
                'validation_questions': sorted({' '.join(r['state']['question'].split()) for r in valid})}
    if partial_training_labels:
        artifact['ablation']['partial_training_labels'] = True
    controller = Controller(artifact)
    # Group equivalent questions even when imported data assigns different IDs.
    problems = sorted(train_questions)
    by_problem = {p: [r for r in train if ' '.join(r['state']['question'].split()) == p] for p in problems}
    for member in range(ensemble):
        rng = random.Random(seed+member)
        sampled = [row for _ in problems for row in by_problem[rng.choice(problems)]]
        # Rare eligible actions can be absent in a bootstrap draw. Use all training
        # states for this member rather than silently fitting an unsupported head.
        if any(not any(a in r['q'] for r in sampled) for a in actions):
            sampled = list(train)
        weights = {a: [0.]*(width+1) for a in actions}
        for epoch in range(epochs):
            rng.shuffle(sampled)
            rate = learning_rate / (1 + epoch/100)
            for row in sampled:
                x = controller.vector(row['features'])
                active = list(row['q'])
                predictions = {a: dot(weights[a], x) for a in active}
                gradients = {a: 2*(predictions[a]-row['q'][a])/len(active) for a in active}
                pairs = list(combinations(active, 2))
                for a, b in pairs:
                    delta = row['q'][a]-row['q'][b]
                    if abs(delta) < 1e-8:
                        continue
                    # Small noisy gaps must not create the same ranking force as
                    # a clearly separated action pair. No significance claim here.
                    errors = row.get('standard_error', {})
                    noise = math.hypot(errors.get(a) or 0., errors.get(b) or 0.)
                    confidence = abs(delta)/(abs(delta)+noise)
                    sign = 1 if delta > 0 else -1
                    margin = max(-40., min(40., sign*(predictions[a]-predictions[b])))
                    g = -ranking_weight * confidence * sign / (1+math.exp(margin)) / max(1, len(pairs))
                    gradients[a] += g
                    gradients[b] -= g
                for action in active:
                    g = max(-10., min(10., gradients[action]))
                    for j in range(width+1):
                        weights[action][j] -= rate*(g*x[j] + (0.001*weights[action][j] if j else 0))
        if not all(math.isfinite(v) for w in weights.values() for v in w):
            raise ValueError('Nonfinite model weights')
        artifact['members'].append(weights)
    metrics = {}
    for action in actions:
        residuals = []
        for row in valid:
            if action in row['q']:
                predicted = controller.predict(row['features'], [action])[action]['mean']
                residuals.append(abs(predicted-row['q'][action]))
        # No calibration for a rare action => mask it at deployment.
        if not residuals:
            continue
        artifact['calibration'][action] = quantile(residuals, 0.9)
        metrics[action] = {'states': len(residuals), 'mae': sum(residuals)/len(residuals),
                           'rmse': (sum(x*x for x in residuals)/len(residuals))**0.5,
                           'absolute_residual_q90': artifact['calibration'][action]}
    artifact['trained_actions'] = [a for a in actions if a in artifact['calibration']]
    if 'STOP' not in artifact['trained_actions']:
        raise ValueError('No validation STOP outcomes for calibration')
    artifact['advantage_calibration'] = {}
    for action in artifact['trained_actions']:
        if action == 'STOP':
            continue
        residuals = []
        for row in valid:
            if action in row['q'] and 'STOP' in row['q']:
                predicted = controller.predict(row['features'], [action, 'STOP'])
                gap = predicted[action]['mean']-predicted['STOP']['mean']
                residuals.append(abs(gap-(row['q'][action]-row['q']['STOP'])))
        if residuals:
            artifact['advantage_calibration'][action] = quantile(residuals, 0.9)
    return controller, {'train_questions': len(train_questions),
                        'advantage_calibration': artifact['advantage_calibration'],
                        'train_states': len(train), 'validation_states': len(valid),
                        'calibration': metrics, 'note': 'Validation diagnostics; use independent test problems for final claims'}
