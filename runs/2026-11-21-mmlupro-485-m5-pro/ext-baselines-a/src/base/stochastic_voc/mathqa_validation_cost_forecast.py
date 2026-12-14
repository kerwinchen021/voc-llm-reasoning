"""Fit generated-token forecasts for a selected candidate before independent evaluation."""

from hashlib import sha256
import json

import numpy as np

from stochastic_voc import checkpoint_cost_forecast as cost
from stochastic_voc import mathqa_earlier_cap_development as dev
from stochastic_voc import mathqa_late_actions as late
from stochastic_voc import mathqa_original_phase_cost_analysis as phase
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings


PENALTIES=(16.,48.,192.,768.)


def data(reg,rows):
    cfg,_=settings(reg.with_name('controller.json'))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    ids,query,features=[],[],[]
    for row in rows:
        q=row['problem_id']
        v=phase.feature_layout(bank[q],row)
        ids.append(q)
        query.append(v[0])
        features.append(v[3])
    return ids,(np.asarray(query),np.asarray(features))


def fit(policy):
    limit,_=policy
    menu=dev.FULL_MENU.index(tuple(policy))
    decisions=json.loads((dev.ROOT/'DECISIONS.json').read_text())
    ids,features,targets=[],[],[]
    for name in dev.PANELS:
        _,seeds,all_rows=dev.development.history(name)
        reg=late.old.REG if name=='old400' else late.earlier.REG
        keys,_,target=dev.panel(name)
        idx={q:i for i,q in enumerate(keys)}
        rows=[r for r in all_rows if decisions[name][r['problem_id']][0]=='fallback']
        selected,x=data(reg,rows)
        ids.extend(selected)
        features.append(x)
        targets.extend(target[idx[r['problem_id']],seeds.index(r['seed']),menu,1] for r in rows)
    groups=sorted(set(ids),key=lambda q:sha256(('mathqa-validation-cost|'+q).encode()).digest())
    assignment={q:i%5 for i,q in enumerate(groups)}
    fold=np.asarray([assignment[q] for q in ids])
    y=np.asarray(targets)
    maximum=256+512+limit+late.RETRY
    models={}
    for i,stage in enumerate(('initial_query','native_state_with_chosen_q_action')):
        x=np.concatenate([panel[i] for panel in features])
        penalties=[]
        for value in PENALTIES:
            scores=np.empty(len(y))
            for k in range(5):
                train,held=fold!=k,fold==k
                scores[held]=np.clip(cost.predict(cost.fit(x[train],y[train],value),x[held]),256,maximum)
            penalties.append((cost.measures(scores,y)['wape'],value))
        wape,strength=min(penalties)
        models[stage]=dict(model=cost.fit(x,y,strength),training_reg=strength,grouped_wape=wape)
    return dict(training_fallback_questions=len(groups),maximum_output=maximum,models=models,
        expected_program_tokens=0,training_uses_old_panels_only=True)


def measure(reg,rows,frozen):
    fallback=[r for r in rows if r.get('original_state') is not None]
    ids,features=data(reg,fallback)
    actual=np.asarray([r['output_tokens'] for r in fallback])
    assert len(actual)==2*len(set(ids))
    output={}
    for x,(stage,parameters) in zip(features,frozen['models'].items(),strict=True):
        forecast=np.clip(cost.predict(parameters['model'],x),256,frozen['maximum_output'])
        output[stage]=cost.measures(forecast,actual)
    return dict(questions=len(set(ids)),states=len(ids),predictions=output)
