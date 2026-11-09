"""Question-grouped shared marginal-value model for measured reasoning budgets.

This focused VoC component chooses STOP or a continuation token allowance.
It does not evaluate VERIFY/RESTART or claim calibrated confidence intervals.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest,require
from voc_controller.gain_model import encode,fit_encoder,predict_head,ridge
from voc_controller.state import State
from voc_controller.train_gain import load_training

BUDGETS=(0,128,512,1536)
PRICES=(0.,.05,.1,.2,.4,.8)
OLD_SOURCES=('artifacts/gain-study-20261109/run/collection100-r4',
             'artifacts/crossfit-refinement-20261109/run/collection100-r4')


def canonical_state(row):
    # Constant total allowance; the candidate continuation budget is a separate input.
    return State.from_dict({**row,'remaining':5632})


def design(state,encoder,budget,budget_aware=True):
    x=encode(canonical_state(state),encoder)
    if not budget_aware:return x
    b=budget/1536
    return np.concatenate((x,[b,np.log1p(budget)/np.log1p(1536)],x[:len(encoder['mean'])]*b,
                           [float(budget==v) for v in BUDGETS[1:]]))


def training_items(new_collection,additional_collection=None):
    old,manifests,hashes=load_training(OLD_SOURCES)
    items=[]
    for row in old:
        observed={0:row['observed']['STOP'][:2]}
        if 'CONTINUE' in row['observed']:observed[512]=row['observed']['CONTINUE'][:2]
        items.append({'state':row['state'],'question_key':' '.join(row['state']['question'].split()),
                      'observed':observed})
    root=Path(new_collection);m=json.loads((root/'manifest.json').read_text())
    require(m['purpose']=='budget_train' and m['status']=='complete','Need complete training-only budget labels')
    require(m['dataset']['split']=='train','Test data cannot enter fitting')
    require(m['graders']==['numeric_v2'] and m['verification_protocol']==2,'Frozen grading/features changed')
    for key in ('model_id','resolved_revision','chat_template_sha256','dtype'):
        require(m['model'][key]==manifests[0]['model'][key],'Frozen inference model changed')
    require(m['run_config']['sampling']==manifests[0]['run_config']['sampling'] and
            m['run_config']['answer_budget']==4096,'Sampling/final-answer protocol changed')
    states=[json.loads(l) for l in (root/'states.jsonl').read_text().splitlines()]
    rows=[json.loads(l) for l in (root/'rollouts.jsonl').read_text().splitlines()]
    grouped={}
    for row in rows:grouped.setdefault((row['state_id'],row['budget']),[]).append(row)
    for item in states:
        observed={}
        for budget in item['available_budgets']:
            samples=grouped[item['state_id'],budget]
            require(len(samples)==2 and all(r['cost']['complete'] and r['status'] in
                    ('ok','invalid_answer','premature_eos') for r in samples),'Incomplete budget labels')
            observed[budget]=[sum(r['correct'] for r in samples)/2,
                              sum(r['cost']['generated_tokens'] for r in samples)/2/1024]
        items.append({'state':item['state'],'question_key':' '.join(item['state']['question'].split()),'observed':observed})
    require(len({r['question_key'] for r in items})==len(items),'Duplicate training question groups')
    for name in ('manifest.json','states.jsonl','rollouts.jsonl'):
        hashes['budget_train:'+name]=digest(root/name)
    if additional_collection:
        additional,additional_hashes=training_items(additional_collection)
        items.extend(additional[len(old):])
        hashes.update({'additional:'+k:v for k,v in additional_hashes.items() if k.startswith('budget_train:')})
        require(len({r['question_key'] for r in items})==len(items),'Duplicate extended training question')
    return items,hashes


def fit(items,family,alpha,budget_aware=True):
    encoder=fit_encoder([canonical_state(r['state']) for r in items],family)
    xs=[];ys=[];weights=[]
    for row in items:
        for b,(p,c) in row['observed'].items():
            if b:
                xs.append(design(row['state'],encoder,b,budget_aware));p0,c0=row['observed'][0]
                ys.append([p-p0,c-c0]);weights.append(1/(len(row['observed'])-1))
    stop_x=np.asarray([encode(canonical_state(r['state']),encoder) for r in items])
    stop_y=np.asarray([r['observed'][0] for r in items])
    return {'encoder':encoder,'gain_head':ridge(np.asarray(xs),np.asarray(ys),alpha,weights),
            'stop_head':ridge(stop_x,stop_y,alpha,np.ones(len(items))),
            'family':'budget_gain_v1','ridge_alpha':alpha,'risk':0.,'widths':{},'budget_aware':budget_aware}


def predictions(model,state):
    out={0:{'delta_correctness':0.,'delta_tokens':0.}}
    for b in BUDGETS[1:]:
        p,c=predict_head(model['gain_head'],design(state,model['encoder'],b,model.get('budget_aware',True)))
        out[b]={'delta_correctness':float(np.clip(p,-1,1)),
                'delta_tokens':float(np.clip(c*1024,-4096,5632))}
    return out


def choose(values,available,cap,price,risk=0.,widths=None):
    allowed=[b for b in available if b<=cap];fallback=max(allowed)
    scores={b:values[b]['delta_correctness']-price*values[b]['delta_tokens']/1024 for b in allowed}
    widths=widths or {}
    challengers={b:s-scores[fallback]-risk*max(widths.get(str(b),0.),widths.get(str(fallback),0.))
                 for b,s in scores.items() if b!=fallback}
    positive=[b for b in challengers if challengers[b]>1e-12]
    return max(positive,key=lambda b:(challengers[b],-b)) if positive else fallback


def paired_metrics(items,chosen):
    d=[];cost=[];accuracy=[]
    for row,b in zip(items,chosen):
        ref=512 if 512 in row['observed'] else 0;p,c=row['observed'][b];rp,rc=row['observed'][ref]
        d.append(p-rp-.1*(c-rc));cost.append(c*1024);accuracy.append(p)
    se=float(np.std(d,ddof=1)/np.sqrt(len(d)))
    return {'utility_difference_vs_fixed512':float(np.mean(d)),'empirical_se':se,
            'selection_score':float(np.mean(d)-se),'accuracy':float(np.mean(accuracy)),
            'incremental_tokens':float(np.mean(cost))}


def train(new_collection,additional_collection=None,budget_aware=True):
    items,hashes=training_items(new_collection,additional_collection)
    order=sorted(range(len(items)),key=lambda i:hashlib.sha256(('budget42:'+items[i]['question_key']).encode()).hexdigest())
    folds=[order[j::5] for j in range(5)]
    records=[];best=None;cache={}
    for family in ('counts','text'):
        for alpha in (10.,100.,1000.):
            oof=[None]*len(items);stop_p=[None]*len(items)
            for held in folds:
                held_set=set(held);model=fit([r for i,r in enumerate(items) if i not in held_set],family,alpha,budget_aware)
                for i in held:
                    oof[i]=predictions(model,items[i]['state'])
                    stop_p[i]=float(np.clip(predict_head(model['stop_head'],encode(canonical_state(items[i]['state']),model['encoder']))[0],0,1))
            widths={}
            for b in BUDGETS[1:]:
                residual=[abs(oof[i][b]['delta_correctness']-(r['observed'][b][0]-r['observed'][0][0]))
                          for i,r in enumerate(items) if b in r['observed']]
                widths[str(b)]=float(np.quantile(residual,.9,method='higher')) if len(residual)>=3 else 2.
            widths['0']=0.
            for risk in (0.,.1,.25):
                choices=[choose(v,[b for b in r['observed'] if b in (0,512)],512,.1,risk,widths)
                         for r,v in zip(items,oof)]
                metrics=paired_metrics(items,choices)
                record={'feature_family':family,'ridge_alpha':alpha,'risk':risk,**metrics}
                records.append(record);key=(metrics['selection_score'],-metrics['incremental_tokens'],risk,alpha,family=='counts')
                if best is None or key>best[0]:
                    best=(key,record,copy.deepcopy(widths));cache={'oof':oof,'stop_probability':stop_p}
    selected=best[1];model=fit(items,selected['feature_family'],selected['ridge_alpha'],budget_aware)
    model.update(risk=selected['risk'],widths=best[2])
    thresholds=[]
    for threshold in (0.,.5,.65,.75,.85,.95,1.1):
        choices=[0 if p>=threshold else (512 if 512 in r['observed'] else 0)
                 for r,p in zip(items,cache['stop_probability'])]
        metrics=paired_metrics(items,choices);thresholds.append({'threshold':threshold,**metrics})
    threshold=max(thresholds,key=lambda r:(r['selection_score'],-r['incremental_tokens']))['threshold']
    model.update(confidence_threshold=threshold,input_sha256=hashes,training_questions=[r['question_key'] for r in items],
                 prices=list(PRICES),budgets=list(BUDGETS),answer_budget=4096,
                 selection_note='Training-only grouped5-fold selection at cap512 and price.1; no new test outcomes.',
                 uncertainty_note='Empirical success residual penalties; not calibrated Q confidence intervals.',
                 source_sha256=digest(__file__))
    collection_manifest=json.loads((Path(new_collection)/'manifest.json').read_text())
    model['solver_model']=collection_manifest['model']
    model['sampling']=collection_manifest['run_config']['sampling']
    report={'training_questions':len(items),'budget_aware':budget_aware,'selection_grid':records,'selected':selected,
            'confidence_grid':thresholds,'fold_question_keys':[[items[i]['question_key'] for i in f] for f in folds],
            'cv_role':'training-selection CV; not independent confirmation and not a new nested-CV estimate',
            'test_outcomes_used':False,'input_sha256':hashes}
    return model,report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',required=True);parser.add_argument('--output',required=True);parser.add_argument('--report',required=True)
    parser.add_argument('--additional-collection');parser.add_argument('--budget-blind',action='store_true')
    args=parser.parse_args();model,report=train(args.collection,args.additional_collection,not args.budget_blind)
    for name,value in ((args.output,model),(args.report,report)):
        with Path(name).open('x') as handle:handle.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'training_questions':report['training_questions'],'selected':report['selected'],'test_outcomes_used':False}))
