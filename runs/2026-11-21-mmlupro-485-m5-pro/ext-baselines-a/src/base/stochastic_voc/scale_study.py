"""Nested same-architecture training study on historical training/validation only.

No current evaluation, independent-reference, or new confirmation outcomes are
read. This is a one-budget development study, not a predictive scaling law.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from stochastic_voc.data import digest, write
from stochastic_voc.mechanism import bootstrap_thompson_distribution
from stochastic_voc.policies import make_policy, robust_q_scale
from voc_controller.model import Controller, dot, fit
from voc_controller.pipeline import read_jsonl, targets, utility
from voc_controller.state import ACTIONS, State

SOURCE=Path('artifacts/gain-study-20261109/run/collection100-r4')
BASELINE=Path('artifacts/gain-study-20261109/run/models/legacy-newdata-0.1.json')
PLAN=Path('research/stochastic_voc/TRAINING_SCALE-v2.json')
OUTPUT=Path('artifacts/stochastic-development-v2/scale')


def ordered_subset(items, seed, fraction):
    train=[r for r in items if r['partition']=='train']
    order=sorted(train,key=lambda r:hashlib.sha256(
        f"scale-v2|{seed}|{r['state']['problem_id']}".encode()).hexdigest())
    ids={r['state_id'] for r in order[:math.ceil(len(train)*fraction)]}
    # Preserve source order for exact full-data baseline reproduction.
    return [r for r in items if r['partition']=='validation' or r['state_id'] in ids]


def bootstrap_fallbacks(items, seed, ensemble=5):
    train=[r for r in items if r['partition']=='train']
    problems=sorted({' '.join(r['state']['question'].split()) for r in train})
    by={p:[r for r in train if ' '.join(r['state']['question'].split())==p] for p in problems}
    actions={a for r in train for a in r['q']}
    values=[]
    for head in range(ensemble):
        rng=random.Random(seed+head)
        sampled=[row for _ in problems for row in by[rng.choice(problems)]]
        values.append(any(not any(a in r['q'] for r in sampled) for a in actions))
    return values


def prepare():
    if PLAN.exists():raise FileExistsError(PLAN)
    items,manifest=targets(SOURCE,.1,0.)
    variants=[]
    for nesting_seed,fit_seed in [(41001,42),(41003,43),(41009,44)]:
        for fraction in [.1,.25,.5,.75,1.]:
            selected=ordered_subset(items,nesting_seed,fraction)
            train=[r for r in selected if r['partition']=='train']
            variants.append(dict(id=f'n{nesting_seed}-d{fraction:g}',nesting_seed=nesting_seed,
                fit_seed=fit_seed,fraction=fraction,training_question_ids=[r['state']['problem_id'] for r in train],
                training_questions=len(train),action_coverage={a:sum(a in r['eligible'] for r in train) for a in ACTIONS}))
    plan=dict(created_utc=datetime.now(timezone.utc).isoformat(),phase='P3_one_budget_development',
        source=str(SOURCE),baseline=str(BASELINE),baseline_sha256=digest(BASELINE),
        source_hashes={n:digest(SOURCE/n) for n in ['manifest.json','states.jsonl','rollouts.jsonl']},
        architecture='Original five-head linear Q; original 10 causal features and fitting function unchanged',
        fit_kwargs=dict(epochs=300,ensemble=5,learning_rate=.01,ranking_weight=.2,penalty=.1,seconds_weight=0.),
        variants=variants,remaining_budget=4608,step_cap=512,answer_cap=4096,
        normalized_temperatures=[0.,.02,.05,.1,.2,.5,1.,2.],epsilon_grid=[.05,.1,.2,.4],
        selection='Minimum validation full tokens at accuracy >= the original full-data greedy accuracy; report target savings separately',
        selection_ties='Higher accuracy, then smaller identifier',
        validation_questions=30,evaluation_outcomes_used=False,
        hypothesis='More training evidence may or may not change useful stochasticity; no monotonic trend imposed',
        limits=['Original validation outcomes were used by prior experiments; this is development only.',
                'Nested question sets and common validation create dependence.',
                'Only the established remaining budget is tested; cost constraints are not additional decoding budgets.',
                'Unsupported feasible actions make a variant ineligible, not silently masked.',
                'Bootstrap fallback to all fit states is measured; head disagreement is not a calibrated posterior.',
                'Fresh independent confirmation is required before any performance success claim.'])
    write(PLAN,plan)
    return plan


def predictions(model, items):
    out=[]
    for row in items:
        state=State.from_dict(row['state']);allowed=row['eligible']
        greedy,values=model.choose(state,allowed,conservative=False)
        if set(values)!=set(allowed):raise ValueError('Unsupported feasible action')
        conservative,_=model.choose(state,allowed,conservative=True)
        vector=model.vector(row['features'])
        heads=[{a:dot(h[a],vector) for a in allowed} for h in model.artifact['members']]
        out.append(dict(item=row,state=state,q={a:v['mean'] for a,v in values.items()},heads=heads,
                        greedy=greedy,conservative=conservative))
    return out


def score(spec, rows, groups):
    scores=[];entropies=[];frequencies=Counter()
    for r in rows:
        allowed=r['item']['eligible'];kind=spec['kind']
        if kind in ('always_stop','legacy_conservative'):
            action='STOP' if kind=='always_stop' else r['conservative']
            p={a:float(a==action) for a in allowed}
        elif kind=='bootstrap_thompson':
            p=dict(zip(allowed,bootstrap_thompson_distribution(r['heads'],allowed)))
        else:
            p=make_policy(spec).select_action(r['state'],r['q'],allowed,random.Random(0)).probabilities
        point=np.zeros(3)
        for a,prob in p.items():
            y=groups[(r['item']['state_id'],a)]
            point+=prob*np.mean([[x['correct'],len(r['state'].reasoning)+x['cost']['generated_tokens'],utility(x,.1,0.)] for x in y],axis=0)
            frequencies[a]+=prob/len(rows)
        scores.append(point);entropies.append(-sum(v*math.log(v) for v in p.values() if v))
    point=np.mean(scores,axis=0)
    return dict(accuracy=float(point[0]),full_tokens=float(point[1]),utility=float(point[2]),
                entropy=float(np.mean(entropies)),action_frequencies=dict(frequencies),questions=len(rows))


def candidates(model, rows, training, plan):
    sigma,_=robust_q_scale([r['q'] for r in rows],partition='validation')
    counts=Counter(r['greedy'] for r in training)
    prior={a:(counts[a]+1)/(len(training)+4) for a in ACTIONS}
    specs=[('greedy',dict(kind='greedy')),('legacy_conservative',dict(kind='legacy_conservative')),
           ('always_stop',dict(kind='always_stop')),('uniform',dict(kind='uniform')),
           ('bootstrap_thompson',dict(kind='bootstrap_thompson'))]
    specs.extend((f'epsilon-{e:g}',dict(kind='epsilon_greedy',epsilon=e)) for e in plan['epsilon_grid'])
    for c in plan['normalized_temperatures']:
        if c==0:continue
        specs.append((f'softmax-{c:g}',dict(kind='softmax',temperature=c*sigma)))
        for k in [2,3]:specs.append((f'top{k}-{c:g}',dict(kind='top_k_softmax',temperature=c*sigma,k=k)))
        specs.append((f'reference-{c:g}',dict(kind='reference_softmax',temperature=c*sigma,
            reference=prior,reference_provenance='smoothed greedy choices on this training subset only')))
    return specs,sigma


def run():
    plan=json.loads(PLAN.read_text())
    assert digest(BASELINE)==plan['baseline_sha256']
    for name,h in plan['source_hashes'].items():assert digest(SOURCE/name)==h
    OUTPUT.mkdir(parents=True,exist_ok=False)
    items,manifest=targets(SOURCE,.1,0.);groups=defaultdict(list)
    for r in read_jsonl(SOURCE/'rollouts.jsonl'):groups[(r['state_id'],r['action'])].append(r)
    valid=[r for r in items if r['partition']=='validation'];original=json.loads(BASELINE.read_text())
    original_rows=predictions(Controller(original),valid)
    reference=score(dict(kind='greedy'),original_rows,groups)
    results=[];start=time.perf_counter()
    for variant in plan['variants']:
        print(json.dumps({'event':'fit_start','id':variant['id'],'questions':variant['training_questions']}),flush=True)
        subset=ordered_subset(items,variant['nesting_seed'],variant['fraction'])
        before=time.perf_counter();model,fit_metrics=fit(subset,seed=variant['fit_seed'],**plan['fit_kwargs'])
        fit_s=time.perf_counter()-before
        model.artifact.update(collection_manifest=manifest,input_sha256={f'source0:{k}':v for k,v in plan['source_hashes'].items()},
            training_scale_protocol_sha256=digest(PLAN),training_subset=variant)
        model_path=OUTPUT/(variant['id']+'.json');write(model_path,model.artifact)
        rec=dict(**variant,fit_wall_s=fit_s,fit_metrics=fit_metrics,checkpoint=str(model_path),
                 checkpoint_sha256=digest(model_path),bootstrap_coverage_fallbacks=bootstrap_fallbacks(subset,variant['fit_seed']))
        if variant['fraction']==1 and variant['fit_seed']==42:
            difference=max(abs(x-y) for a,b in zip(model.artifact['members'],original['members']) for action in a for x,y in zip(a[action],b[action]))
            rec['original_parameter_max_absolute_difference']=difference
            if difference>1e-10:raise ValueError('Full-data original fitting did not reproduce; investigate before proceeding')
        try:
            rows=predictions(model,valid)
            training=predictions(model,[r for r in subset if r['partition']=='train'])
            specs,sigma=candidates(model,rows,training,plan)
            grid=[dict(id=name,spec=spec,metrics=score(spec,rows,groups)) for name,spec in specs]
            qualified=[r for r in grid if r['metrics']['accuracy']>=reference['accuracy']-1e-12]
            winner=min(qualified,key=lambda r:(r['metrics']['full_tokens'],-r['metrics']['accuracy'],r['id'])) if qualified else None
            rec.update(status='complete',sigma_q=sigma,candidates=grid,validation_selected=winner,
                token_saving_vs_original_greedy=(1-winner['metrics']['full_tokens']/reference['full_tokens']) if winner else None,
                q_rmse=float(np.sqrt(np.mean([(r['q'][a]-r['item']['q'][a])**2 for r in rows for a in r['q']]))),
                selected_bias=float(np.mean([r['q'][r['greedy']]-r['item']['q'][r['greedy']] for r in rows])))
        except ValueError as error:
            if str(error)!='Unsupported feasible action':raise
            rec.update(status='unsupported_action_coverage',reason=str(error))
        results.append(rec)
        write(OUTPUT/'summary.json',dict(status='running',reference=reference,variants=results,
             plan_sha256=digest(PLAN),elapsed_s=time.perf_counter()-start,scope='Historical training/validation development only'))
        print(json.dumps({'event':'fit_complete','id':variant['id'],'fit_s':fit_s,'status':rec['status'],
                          'selected':rec.get('validation_selected',{}).get('id') if rec.get('validation_selected') else None,
                          'token_saving':rec.get('token_saving_vs_original_greedy')}),flush=True)
    out=json.loads((OUTPUT/'summary.json').read_text());out.update(status='complete',finished_utc=datetime.now(timezone.utc).isoformat())
    write(OUTPUT/'summary.json',out)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps({'protocol':str(PLAN),'variants':len(prepare()['variants'])}))
    else:run()
