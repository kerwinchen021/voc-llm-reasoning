"""Separate causal token-cost estimation; never rewrites the original Q target."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from stochastic_voc.data import digest, write
from voc_controller.pipeline import read_jsonl, targets
from voc_controller.state import ACTIONS, FEATURES

SOURCE=Path('artifacts/gain-study-20261109/run/collection100-r4')
PLAN=Path('research/stochastic_voc/TOKEN_PREDICTION-v2.json')
OUTPUT=Path('artifacts/stochastic-development-v2/cost')


def fit_cost(items, groups, spec):
    if not items or any(r['partition']!='train' for r in items):
        raise ValueError('Cost fitting may read training questions only')
    x=np.asarray([r['features'] for r in items],dtype=float)
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-5]=1.
    x=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    artifact=dict(spec=spec,feature_names=list(FEATURES),mean=mean.tolist(),scale=scale.tolist(),
        heads={},fit_question_ids=[r['state']['problem_id'] for r in items],
        target='Expected incremental generated tokens, action plus forced finalization',
        full_accounting='Add the observed prefix length at prediction; no discarded work is refunded',
        q_penalty_note='Original Q already includes cost; this separate predictor does not subtract it again')
    for action in ACTIONS:
        selected=[i for i,r in enumerate(items) if action in r['eligible']]
        if not selected:continue
        ys=np.asarray([np.mean([v['cost']['generated_tokens'] for v in groups[(items[i]['state_id'],action)]]) for i in selected])
        if spec['family'] in ('mean','median'):
            artifact['heads'][action]=dict(constant=float(np.mean(ys) if spec['family']=='mean' else np.median(ys)))
            continue
        xx=x[selected];target=np.log1p(ys) if spec['family']=='log_ridge' else ys/1024
        reg=np.eye(xx.shape[1])*spec['alpha'];reg[0,0]=0.
        beta=np.linalg.solve(xx.T@xx+reg,xx.T@target)
        smear=float(np.mean(np.exp(target-xx@beta))) if spec['family']=='log_ridge' else 1.
        artifact['heads'][action]=dict(beta=beta.tolist(),smear=smear)
    return artifact


def predict_cost(artifact, item, action):
    if action not in item['eligible'] or action not in artifact['heads']:
        raise ValueError('No supported cost prediction for feasible action')
    h=artifact['heads'][action];family=artifact['spec']['family']
    if 'constant' in h:result=h['constant']
    else:
        x=np.r_[1.,(np.asarray(item['features'])-artifact['mean'])/artifact['scale']]
        y=float(x@h['beta'])
        result=math.exp(min(30.,y))*h['smear']-1 if family=='log_ridge' else y*1024
    maximum=min(item['state']['remaining'],4096 if action=='STOP' else 4608)
    return float(np.clip(result,0,maximum))


def measures(rows, tail_cut=None, radius=None):
    truth=np.asarray([r['actual_full'] for r in rows]);pred=np.asarray([r['predicted_full'] for r in rows]);error=np.abs(truth-pred)
    out=dict(observations=len(rows),questions=len({r['problem_id'] for r in rows}),
        full_token_wape=float(error.sum()/truth.sum()),mae=float(error.mean()),rmse=float(np.sqrt(np.mean(error**2))),
        mean_prediction=float(pred.mean()),mean_actual=float(truth.mean()))
    if tail_cut is not None:
        high=truth>=tail_cut
        out.update(tail_threshold_full_tokens=tail_cut,tail_count=int(high.sum()),
            tail_wape=float(error[high].sum()/truth[high].sum()) if high.any() else None)
    if radius is not None:
        inside=[abs(r['actual_full']-r['predicted_full'])<=radius[r['action']] for r in rows]
        out['empirical_interval_coverage']=float(np.mean(inside))
        out['interval_note']='Training out-of-fold residual widths; diagnostic, not a guaranteed conditional coverage interval'
    return out


def records(model,items,groups):
    means=[];episodes=[]
    for item in items:
        prefix=len(item['state']['reasoning'])
        for action in item['eligible']:
            pred=predict_cost(model,item,action)+prefix
            actual=[r['cost']['generated_tokens']+prefix for r in groups[(item['state_id'],action)]]
            base=dict(problem_id=item['state']['problem_id'],state_id=item['state_id'],action=action,predicted_full=pred)
            means.append(dict(**base,actual_full=float(np.mean(actual))))
            episodes.extend(dict(**base,repeat=i,actual_full=v) for i,v in enumerate(actual))
    return means,episodes


def main():
    if PLAN.exists() or OUTPUT.exists():raise FileExistsError('Keep existing development artifacts')
    specs=[dict(family='mean'),dict(family='median')]+[dict(family=f,alpha=a) for f in ['raw_ridge','log_ridge'] for a in [.1,1.,10.,100.,1000.]]
    items,_=targets(SOURCE,.1,0.);training=[r for r in items if r['partition']=='train'];validation=[r for r in items if r['partition']=='validation']
    ordered=sorted(training,key=lambda r:hashlib.sha256(('cost-v2|'+r['state']['problem_id']).encode()).hexdigest())
    folds={r['state_id']:i%5 for i,r in enumerate(ordered)}
    write(PLAN,dict(created_utc=datetime.now(timezone.utc).isoformat(),source=str(SOURCE),
        source_hashes={n:digest(SOURCE/n) for n in ['manifest.json','states.jsonl','rollouts.jsonl']},
        candidates=specs,folds=folds,selection='Lowest pooled out-of-fold full-token WAPE against per-state four-draw means; no validation labels used in cost-model selection',
        original_q_unchanged=True,test_outcomes_used=False,validation_role='Original 30-question development assessment, not fresh confirmation',
        primary_error='Four-draw per-state expected full-cost WAPE',secondary_error='Individual rollout full-cost WAPE and tail error',
        intervals='Action-specific empirical 90% absolute residual widths on training out-of-fold individual draws; no guarantee'))
    OUTPUT.mkdir(parents=True);groups=defaultdict(list)
    for r in read_jsonl(SOURCE/'rollouts.jsonl'):groups[(r['state_id'],r['action'])].append(r)
    started=time.perf_counter();options=[]
    for spec in specs:
        all_means=[];all_episodes=[]
        for fold in range(5):
            train=[r for r in training if folds[r['state_id']]!=fold];held=[r for r in training if folds[r['state_id']]==fold]
            assert not {r['state_id'] for r in train}&{r['state_id'] for r in held}
            m,e=records(fit_cost(train,groups,spec),held,groups);all_means+=m;all_episodes+=e
        options.append(dict(spec=spec,mean_metrics=measures(all_means),episode_metrics=measures(all_episodes),
                            oof_mean_records=all_means,oof_episode_records=all_episodes))
    winner=min(options,key=lambda r:(r['mean_metrics']['full_token_wape'],json.dumps(r['spec'],sort_keys=True)))
    model=fit_cost(training,groups,winner['spec']);model['protocol_sha256']=digest(PLAN)
    radius={a:float(np.quantile([abs(r['actual_full']-r['predicted_full']) for r in winner['oof_episode_records'] if r['action']==a],.9,method='higher')) for a in ACTIONS}
    model['empirical_abs_error_q90']=radius
    cut=float(np.quantile([r['actual_full'] for r in winner['oof_episode_records']],.9))
    m,e=records(model,validation,groups)
    comparisons=[]
    for option in options:
        cm,ce=records(fit_cost(training,groups,option['spec']),validation,groups)
        comparisons.append(dict(spec=option['spec'],oof=option['mean_metrics'],validation_expected_cost=measures(cm),validation_episode_cost=measures(ce)))
    write(OUTPUT/'model.json',model)
    write(OUTPUT/'summary.json',dict(status='complete',created_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=digest(PLAN),selected=winner['spec'],oof_expected_cost=winner['mean_metrics'],
        oof_episode_cost=winner['episode_metrics'],validation_expected_cost=measures(m,cut,radius),
        validation_episode_cost=measures(e,cut,radius),validation_by_action={a:measures([r for r in e if r['action']==a],cut,radius) for a in ACTIONS},
        all_candidates=comparisons,fit_and_search_wall_s=time.perf_counter()-started,
        test_outcomes_used=False,q_modified=False,scope='Separate cost-estimation development diagnostic; no deployed policy improvement claimed'))
    with (OUTPUT/'predictions.jsonl').open('x') as handle:
        for partition,rows in [('train_oof',winner['oof_episode_records']),('validation',e)]:
            for row in rows:handle.write(json.dumps(dict(partition=partition,**row))+'\n')
    print(json.dumps({'selected':winner['spec'],'validation_expected_cost':measures(m,cut,radius),'validation_episode_cost':measures(e,cut,radius)}))


if __name__=='__main__':main()
