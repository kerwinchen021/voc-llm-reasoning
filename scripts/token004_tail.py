"""Fit and use a prefix-only upper-quantile model of complete answer length."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.optimize import minimize, nnls

from scripts.audit_compare_study import digest
from scripts.dense_stop_design import ACTIONS
from scripts.joint_actions_v2 import available
from scripts.joint_value_v2 import rich_features
from scripts.token004_design import STUDY
from voc_controller.state import State, features


TAIL_WEIGHT = .065
TRAINING = [Path('artifacts') / study / 'run/training/resource-batches.jsonl' for study in (
    'batch-tail-stage-a-20261111', 'advantage-voc-20261112', 'dense-stop-20261113')]


def prefix_features(state):
    return np.r_[features(state), rich_features(state), np.log1p(len(state.prompt))]


def fit_quantile(x, y, q):
    """Smooth pinball regression on log total length. The intercept is unpenalized."""
    def objective(coef):
        residual = y - (coef[0] + x @ coef[1:])
        scale = np.sqrt(residual**2 + .04**2)
        loss = np.mean((q - .5) * residual + .5 * scale) + .02 * np.dot(coef[1:], coef[1:])
        slope = q - .5 + .5 * residual / scale
        return loss, np.r_[-slope.mean(), -(x.T @ slope) / len(y) + .04 * coef[1:]]

    start = np.r_[np.quantile(y, q), np.zeros(x.shape[1])]
    fit = minimize(objective, start, jac=True, method='L-BFGS-B')
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f'Quantile regression did not converge: {fit.message}')
    return fit.x.tolist()


def pinball(y, pred, q):
    e = y - pred
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))


def train(destination):
    # All inputs here are training collections. No deployment outcomes are read.
    cache, labels, batches = {}, [], []
    for path in TRAINING:
        with path.open() as file:
            for line in file:
                block = json.loads(line)
                queries = block['queries']
                if not all(q['decision']['action_id'] in ACTIONS for q in queries):
                    continue
                lengths, prompts = [], []
                for query in queries:
                    state = State.from_dict(query['state'])
                    if not state.problem_id.startswith('gsm8k:train:'):
                        raise ValueError('Training bank contains a non-training question')
                    action = query['decision']['action_id']
                    cost = query['action_record']['cost']
                    if not cost['complete'] or action not in available(state):
                        raise ValueError('Incomplete or ineligible training action')
                    if state.id not in cache:
                        cache[state.id] = prefix_features(state)
                    length = len(state.reasoning) + cost['generated_tokens']
                    # A repeated uniform branch supplies its own label. Mixed contexts
                    # enter the physical-clock fit and do not duplicate uniform labels.
                    if block['kind'] == 'uniform' and block['target_action_id'] == action:
                        labels.append((action, state.problem_id, state.id, length))
                    lengths.append(length / 1024)
                    prompts.append(len(state.prompt) / 1024)
                batches.append(([1, max(lengths), np.mean(lengths), np.mean(prompts)],
                                block['prefix_wall_seconds'] + block['action_wall_seconds']
                                + block['feature_stage']['wall_seconds']))
    if not labels or not batches:
        raise ValueError('Empty training bank')
    diagnostics, models = {}, {}
    for action in ACTIONS:
        rows = [r for r in labels if r[0] == action]
        x = np.array([cache[r[2]] for r in rows]); y = np.log1p([r[3] for r in rows])
        # Fixed question folds retain all repeats of one prefix on the same side.
        folds = np.array([int(r[1].rsplit(':', 1)[1]) % 4 for r in rows])
        pred, constant = np.empty_like(y), np.empty_like(y)
        for fold in range(4):
            mask = folds != fold
            center, scale = x[mask].mean(0), np.maximum(.1, x[mask].std(0))
            z = np.clip((x-center)/scale, -5, 5)
            beta = np.array(fit_quantile(z[mask], y[mask], .90))
            pred[~mask] = beta[0] + z[~mask] @ beta[1:]
            constant[~mask] = np.quantile(y[mask], .90)
        center, scale = x.mean(0), np.maximum(.1, x.std(0))
        z = np.clip((x-center)/scale, -5, 5)
        beta = fit_quantile(z, y, .90)
        # Use an action-specific constant when its held-out pinball loss is lower.
        use_prefix = pinball(y,pred,.90) < pinball(y,constant,.90)
        models[action] = dict(center=center.tolist(), scale=scale.tolist(), beta=beta,
                              constant_log=float(np.quantile(y,.9)), use_prefix=use_prefix)
        diagnostics[action] = dict(uniform_labels=len(rows), unique_questions=len(set(r[1] for r in rows)),
                                   oof_log_pinball=pinball(y,pred,.90), constant_oof_log_pinball=pinball(y,constant,.90),
                                   oof_coverage=float(np.mean(y <= pred)), prefix_selected=use_prefix)
    clock, _ = nnls(np.array([r[0] for r in batches]), np.array([r[1] for r in batches]))
    model = dict(schema='full_completion_q90_v1', quantile=.90, actions=models, clock=clock.tolist(),
                 coefficient_scope='Length to physical seconds fitted on full measured batch clocks',
                 training_sha256={str(p):digest(p) for p in TRAINING}, training_queries=len(labels),
                 physical_batches=len(batches), diagnostics=diagnostics, tail_weight=TAIL_WEIGHT,
                 cross_validation_unit='question', training_split_only=True)
    destination = Path(destination); destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    return model


@lru_cache(maxsize=32)
def action_plans(eligible):
    plans = np.array(list(product(*eligible)), dtype=np.int8)
    plans.setflags(write=False)
    return plans


def choose(values, states, model, price, calibration=None):
    n = len(states)
    if not 0 < n <= 8 or len(values) != n or model['schema'] != 'full_completion_q90_v1':
        raise ValueError('Invalid tail-control inputs')
    eligible = tuple(tuple(i for i,a in enumerate(ACTIONS) if a in available(s)) for s in states)
    plans = action_plans(eligible); idx = np.arange(n)
    mean = np.array([[len(s.reasoning) + v[a]['action_tokens'] for a in ACTIONS] for s,v in zip(states,values)])
    gain = np.array([[v[a]['gain_over_stop'] for a in ACTIONS] for v in values])
    x = np.stack([prefix_features(s) for s in states]); upper = mean.copy()
    for j,action in enumerate(ACTIONS):
        head=model['actions'][action]
        z=np.clip((x-head['center'])/head['scale'],-5,5)
        beta=np.asarray(head['beta'])
        log_q=beta[0]+z@beta[1:] if head['use_prefix'] else head['constant_log']
        upper[:,j]=np.maximum(mean[:,j],np.clip(np.expm1(np.clip(log_q,0,9)),1,4096+256+(0,128,512)[j]))
    refs=np.array([2 if 2 in row else 0 for row in eligible]); reference=mean[idx,refs].mean()
    chosen_means=mean[idx,plans]; chosen_upper=upper[idx,plans]
    c=np.asarray(model['clock']); prompt=np.mean([len(s.prompt) for s in states])/1024
    def clocks(means,uppers):
        return c[0]+c[1]*uppers.max(axis=-1)/1024+c[2]*means.mean(axis=-1)/1024+c[3]*prompt
    neutral=float(clocks(mean[idx,refs],upper[idx,refs])); scale=(calibration or {}).get('tail_scale',1.)
    risk=clocks(chosen_means,chosen_upper)
    expected=gain[idx,plans].mean(axis=1); tokens=chosen_means.mean(axis=1)
    util=expected-price*tokens/max(1.,reference)-model['tail_weight']*scale*risk/max(neutral,.001)
    best=int(np.lexsort((np.arange(len(plans)),tokens,-util))[0]); picks=plans[best]
    wall=float(clocks(chosen_means[best],chosen_means[best]))*(calibration or {}).get('mean_scale',1.)
    return [ACTIONS[j] for j in picks], dict(batch_seconds=wall,tail_batch_seconds=float(risk[best]*scale)), dict(
        policy='token004_full_completion_tail', price=price, tail_weight=model['tail_weight'],
        tail_scale=scale, reference_tokens=float(reference), predicted_full_generated_tokens=float(tokens[best]),
        predicted_gain_over_stop=float(expected[best]), max_q90_tokens=float(chosen_upper[best].max()),
        plans=len(plans), chosen_q90_tokens=chosen_upper[best].tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=STUDY/'tail-model.json')
    result=train(parser.parse_args().output)
    print(json.dumps({k:result[k] for k in ('training_queries','physical_batches','diagnostics')},indent=2))
