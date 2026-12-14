"""B/C-informed, training-only action-specific heads with a Fixed512 fallback.

All model fits use the existing320 training questions. New120 questions supply
nested question-grouped validation, with old200 fit-only. The B/C test result
motivates the fallback change but never supplies fitting/calibration labels.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import budget_gain as base
from scripts.audit_compare_study import digest,require

ANCHOR=512
RISKS=(0.,.05,.1,.25,.5,1.)


# Each action has its own gain/cost intercept and slopes. Old512-only labels
# cannot determine the mean128/1536 response through a shared budget head.
def fit(items,family,alpha):
    from voc_controller.gain_model import encode,fit_encoder,ridge
    encoder=fit_encoder([base.canonical_state(r['state']) for r in items],family)
    heads={}
    for budget in base.BUDGETS[1:]:
        subset=[r for r in items if budget in r['observed']]
        require(subset,'Missing training observations for action-specific budget')
        x=np.asarray([encode(base.canonical_state(r['state']),encoder) for r in subset])
        y=np.asarray([[r['observed'][budget][j]-r['observed'][0][j] for j in (0,1)] for r in subset])
        heads[str(budget)]=ridge(x,y,alpha,np.ones(len(subset)))
    return {'family':'anchor_action_heads_v1','encoder':encoder,'gain_heads':heads,
            'ridge_alpha':alpha,'training_rows_per_budget':{str(b):sum(b in r['observed'] for r in items) for b in base.BUDGETS[1:]}}


def predict(model,state):
    from voc_controller.gain_model import encode,predict_head
    x=encode(base.canonical_state(state),model['encoder']);values={0:{'delta_correctness':0.,'delta_tokens':0.}}
    for budget in base.BUDGETS[1:]:
        p,c=predict_head(model['gain_heads'][str(budget)],x)
        values[budget]={'delta_correctness':float(np.clip(p,-1,1)),
                        'delta_tokens':float(np.clip(c*1024,-4096,5632))}
    return values


def choose(values,available,cap,price,risk,widths,force_anchor=False):
    allowed=[b for b in available if b<=cap]
    require(allowed,'No eligible anchor action')
    anchor=max(b for b in allowed if b<=min(ANCHOR,cap))
    if force_anchor:return anchor
    score={b:values[b]['delta_correctness']-price*values[b]['delta_tokens']/1024 for b in allowed}
    margin={b:score[b]-score[anchor]-risk*max(widths.get(str(b),0.),widths.get(str(anchor),0.))
            for b in allowed if b!=anchor}
    positive=[b for b in margin if margin[b]>1e-12]
    return max(positive,key=lambda b:(margin[b],-b)) if positive else anchor


def folds(items,old_count,count):
    require(0<=old_count<len(items) and len(items)-old_count>=count,'Insufficient new validation groups')
    keys=[r['question_key'] for r in items]
    require(len(keys)==len(set(keys)),'Duplicate training question')
    order=sorted(range(old_count,len(items)),key=lambda i:hashlib.sha256(('anchor-budget42:'+keys[i]).encode()).hexdigest())
    return [order[j::count] for j in range(count)]


def residual_widths(items,values,indices):
    widths={str(ANCHOR):0.}
    for budget in base.BUDGETS:
        if budget==ANCHOR:continue
        residual=[]
        for i in indices:
            row=items[i]
            if budget not in row['observed'] or ANCHOR not in row['observed']:continue
            observed=row['observed'][budget][0]-row['observed'][ANCHOR][0]
            predicted=values[i][budget]['delta_correctness']-values[i][ANCHOR]['delta_correctness']
            residual.append(abs(predicted-observed))
        widths[str(budget)]=float(np.quantile(residual,.9,method='higher')) if len(residual)>=4 else 2.
    return widths


def select(items,old_count=200,count=4):
    partitions=folds(items,old_count,count);indices=[i for held in partitions for i in held]
    validation=[items[i] for i in indices]
    baseline=base.paired_metrics(validation,[ANCHOR if ANCHOR in r['observed'] else 0 for r in validation])
    best=((0.,-baseline['incremental_tokens'],1,1000.,True),
          {'feature_family':'counts','ridge_alpha':1000.,'risk':1.,'force_anchor':True,**baseline},
          {str(b):0. for b in base.BUDGETS})
    grid=[copy.deepcopy(best[1])]
    for family in ('counts','text'):
        for alpha in (10.,100.,1000.):
            oof={}
            for held in partitions:
                held_set=set(held)
                model=fit([r for i,r in enumerate(items) if i not in held_set],family,alpha)
                for i in held:oof[i]=predict(model,items[i]['state'])
            widths=residual_widths(items,oof,indices)
            for risk in RISKS:
                chosen=[choose(oof[i],list(items[i]['observed']),1536,.1,risk,widths) for i in indices]
                metrics=base.paired_metrics(validation,chosen)
                record={'feature_family':family,'ridge_alpha':alpha,'risk':risk,'force_anchor':False,**metrics}
                grid.append(record)
                key=(metrics['selection_score'],-metrics['incremental_tokens'],0,alpha,family=='counts')
                if key>best[0]:best=(key,record,copy.deepcopy(widths))
    return best[1],best[2],grid


def train(collection,additional):
    items,hashes=base.training_items(collection,additional)
    require(len(items)==320 and all(set(r['observed']) in (set(base.BUDGETS),{0}) for r in items[200:]),
            'Require unchanged320-question training pool and complete new budget labels')
    outer=folds(items,200,5);chosen={};outer_choices=[]
    for held in outer:
        held_set=set(held);fitting=[r for i,r in enumerate(items) if i not in held_set]
        selected,widths,_=select(fitting,200,4)
        model=fit(fitting,selected['feature_family'],selected['ridge_alpha'])
        for i in held:
            chosen[i]=choose(predict(model,items[i]['state']),list(items[i]['observed']),1536,.1,
                             selected['risk'],widths,selected['force_anchor'])
        outer_choices.append({'held_question_keys':[items[i]['question_key'] for i in held],
                              'selected':selected,'widths':widths})
        print(json.dumps({'outer_fold_complete':len(outer_choices),'held_questions':len(held)}),flush=True)
    indices=[i for held in outer for i in held];validation=[items[i] for i in indices]
    metrics=base.paired_metrics(validation,[chosen[i] for i in indices])
    reference_accuracy=float(np.mean([r['observed'][ANCHOR if ANCHOR in r['observed'] else 0][0] for r in validation]))
    reference_tokens=float(np.mean([r['observed'][ANCHOR if ANCHOR in r['observed'] else 0][1]*1024 for r in validation]))
    accuracy_delta=metrics['accuracy']-reference_accuracy
    saving=100*(1-metrics['incremental_tokens']/reference_tokens)
    gate=metrics['selection_score']>0 and accuracy_delta>=-1e-12 and saving>0
    selected,widths,grid=select(items,200,5)
    model=fit(items,selected['feature_family'],selected['ridge_alpha'])
    manifest=json.loads((Path(collection)/'manifest.json').read_text())
    model.update(anchor_budget=ANCHOR,anchor_protocol_version=1,risk=selected['risk'],widths=widths,
        selected_force_anchor=selected['force_anchor'],candidate_enabled_by_training_gate=gate,
        input_sha256=hashes,training_questions=[r['question_key'] for r in items],
        solver_model=manifest['model'],sampling=manifest['run_config']['sampling'],
        prices=list(base.PRICES),budgets=list(base.BUDGETS),answer_budget=4096,
        source_sha256=digest(__file__),base_training_sha256=digest(base.__file__),
        design_informed_by_B_C_results=True,B_C_test_labels_used_for_fitting=False,
        uncertainty_note='Empirical out-of-fold paired correctness residual penalties, not formal confidence intervals.')
    report={'training_questions':320,'old_fit_only_questions':200,'outer_validation_questions':120,
        'outer_folds':outer_choices,'nested_cv_metrics':metrics,'reference_accuracy':reference_accuracy,
        'reference_incremental_tokens':reference_tokens,'accuracy_difference_pp':100*accuracy_delta,
        'incremental_token_saving_percent':saving,'gate_passed':gate,
        'gate_rule':'Outer mean utility minus1 SE>0, nonnegative mean accuracy difference, positive incremental-token savings vs Fixed512.',
        'selected':selected,'selection_grid':grid,'input_sha256':hashes,
        'scope':'Training-side development gate, not independent confirmation; B/C-informed fallback design.',
        'B_C_test_labels_used_for_fitting':False,'fresh_confirmation_required':True,
        'source_sha256':digest(__file__),'base_training_sha256':digest(base.__file__)}
    rows=[{'question_key':items[i]['question_key'],'chosen_budget':chosen[i],
           'observed':items[i]['observed'],'role':'training-side outer validation'} for i in indices]
    return model,report,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('collection','additional-collection','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=False)
    model,report,rows=train(args.collection,args.additional_collection)
    for name,value in [('controller.json',model),('TRAINING_REPORT.json',report),('OUTER_PREDICTIONS.json',rows)]:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('gate_passed','accuracy_difference_pp','incremental_token_saving_percent','nested_cv_metrics')}))


if __name__=='__main__':main()
