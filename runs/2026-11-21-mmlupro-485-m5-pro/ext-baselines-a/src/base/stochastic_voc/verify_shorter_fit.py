"""Fit and compare shorter native prefixes using only historical training labels."""

import argparse
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_early_fit import ALPHAS, FLOORS, MARGINS, PRICES, VARIANTS
from stochastic_voc.verify_early_fit import choose as legacy_choose, fit, load, metrics, vector
from stochastic_voc.verify_gate_fit import fold_assignment
from stochastic_voc.verify_shorter import CAPS, ROOT, verify_inputs
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State


OUTPUT=Path('artifacts/stochastic-verify-shorter-v6')
BASE=Path('outputs/stochastic-verify-early-bridge-v5-shared-61324302/retrieved/outputs/stochastic-verify-early-bridge-v5')


def features(state):
    question=state.question.lower()
    mentioned=len(re.findall(r'\d+(?:\.\d+)?',question))
    return np.r_[vector(state),np.log1p(mentioned),float('average' in question),
                 float(any(term in question for term in ('total','combined','altogether','in all'))),
                 float(any(term in question for term in (' each',' per ','twice','times as'))),
                 np.log1p(question.count(',')+question.count('.'))]


def estimate(model,state):
    x=np.r_[1.,(features(state)-model['mean'])/model['scale']]
    if state.finish_reason == 'eos':
        actions=('ORIGINAL',)
    else:
        actions=[a for a in VARIANTS if a!='RESTART' or state.finish_reason=='length']
    gain={a:float(np.clip(x@model['quality'][a],-1.,1.)) for a in actions}
    cost={a:float(np.clip(x@model['tokens'][a],len(state.reasoning),5200.)) for a in actions}
    return gain,cost


def choose(forecast,recipe):
    gain,cost=forecast
    if recipe['anchor']=='ORIGINAL' or 'STOP' not in gain:
        return legacy_choose(forecast,recipe)
    relative={action:q-gain['STOP'] for action,q in gain.items()}
    supported={action:q for action,q in relative.items() if action=='STOP' or q>=recipe['min_gain']}
    return max(supported,key=lambda a:supported[a]-recipe['price']*(cost[a]-cost['STOP'])/1024.
               -(recipe['verify_margin'] if a.startswith('VERIFY') else 0.))


def extend(raw):
    reg=ROOT/'REGISTRATION.json'
    descriptor=verify_inputs(reg,digest(reg))
    manifest=json.loads((raw/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['training_only'] and not manifest['errors']
    assert manifest['registration_sha256']==digest(reg) and not manifest['confirmation_generated']
    earlier,original=load(BASE)
    history=read_jsonl(Path(descriptor['source']))
    added=read_jsonl(raw/'rollouts.jsonl')
    observed={r['state_id']:r['scenarios'] for r in added}
    assert len(earlier)==len(history)==len(added)==len(observed)==descriptor['questions']
    rows={cap:[] for cap in CAPS}
    for old,item in zip(earlier,history,strict=True):
        for cap in CAPS:
            purchased=observed[item['state_id']][str(cap)]
            partial=State.from_dict(purchased['state'])
            final=purchased['final']
            assert partial.problem_id==old['state'].problem_id
            assert partial.reasoning==old['state'].reasoning[:cap]
            assert grade_answer(final['text'],item['gold'],item['grader']).correct==purchased['correct']
            assert len(final['token_ids'])+cap==purchased['full_tokens']
            paths=dict(old['actions'],STOP=(float(purchased['correct']),purchased['full_tokens']))
            for scenario in ('RESTART','ORIGINAL'):
                quality,cost=paths[scenario]
                paths[scenario]=(quality,cost+cap-32)
            rows[cap].append(dict(old,state=partial,x=features(partial),actions=paths))
    return rows,original


def train(raw,output):
    if output.exists():
        raise FileExistsError(output)
    by_cap,original=extend(raw)
    sample=next(iter(by_cap.values()))
    folds=fold_assignment(sample)
    menu,controls=[],{}
    for cap,rows in by_cap.items():
        for alpha in ALPHAS:
            predictions={}
            for fold in range(5):
                model=fit([r for i,r in enumerate(rows) if folds[i]!=fold],alpha)
                predictions.update({i:estimate(model,r['state']) for i,r in enumerate(rows) if folds[i]==fold})
            estimates=[predictions[i][1] for i in range(len(rows))]
            controls[f'{cap}|{alpha}']={variant:metrics(rows,[variant]*len(rows),estimates) for variant in VARIANTS}
            for anchor,price,floor,margin in product(('ORIGINAL','STOP'),PRICES,FLOORS,MARGINS):
                recipe=dict(anchor=anchor,alpha=alpha,price=price,min_gain=floor,verify_margin=margin)
                picks=[choose(predictions[i],recipe) for i in range(len(rows))]
                menu.append(dict(cap=cap,recipe=recipe,metrics=metrics(rows,picks,estimates)))
    passing=[candidate for candidate in menu if candidate['metrics']['accuracy_difference']>=.001-1e-12]
    dual=[candidate for candidate in passing if candidate['metrics']['output_saving']>=.50]
    if dual:
        result=min(dual,key=lambda c:(-c['metrics']['accuracy'],c['metrics']['output']))
    elif passing:
        result=min(passing,key=lambda c:(c['metrics']['output'],-c['metrics']['accuracy']))
    else:
        result=min(menu,key=lambda c:(-c['metrics']['accuracy'],c['metrics']['output']))
    cap,recipe=result['cap'],result['recipe']
    write(output/'FROZEN.json',dict(created_utc=utc(),training_questions=len(sample),initial_cap=cap,
        original_sha256=original,bridge_sha256=digest(ROOT/'REGISTRATION.json'),raw_sha256=digest(raw/'rollouts.jsonl'),
        early_reward_source_sha256=digest(BASE/'rollouts.jsonl'),fit_sha256=digest(__file__),
        recipe=recipe,model=fit(by_cap[cap],recipe['alpha']),out_of_fold=result['metrics'],
        passing_candidates=len(passing),meeting_both_training_objectives=len(dual),
        confirmation_generated=False))
    write(output/'CROSS_FIT.json',dict(menu=menu,controls=controls))
    print(json.dumps(dict(selected=result,passing=len(passing),meeting_both=len(dual),fixed_stop={
        k:v['STOP'] for k,v in controls.items() if k.endswith('|48.0')})))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    train(args.raw,args.output)
