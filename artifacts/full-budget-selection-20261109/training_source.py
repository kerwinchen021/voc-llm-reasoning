"""Training-only full-action-set validation; pilotA-informed secondary method.

Old200 supply fitting labels, while the new120 supply grouped out-of-fold
selection with all measured budgets. No B/C test data are opened or fitted.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import budget_gain as base_default
from scripts.audit_compare_study import digest,require
from voc_controller.gain_model import encode,predict_head


def validation_folds(items,old_count,folds=5):
    require(0<old_count<len(items) and len(items)-old_count>=folds,'Need old fit-only and new validation groups')
    keys=[r['question_key'] for r in items]
    require(len(keys)==len(set(keys)),'Question groups must be unique')
    order=sorted(range(old_count,len(items)),key=lambda i:hashlib.sha256(('full-budget42:'+keys[i]).encode()).hexdigest())
    return [order[j::folds] for j in range(folds)]


def train(collection,additional_collection,budget_aware=True,base=None):
    base=base or base_default
    items,hashes=base.training_items(collection,additional_collection)
    old_count=200;require(len(items)==320,'Registered method requires320 training questions')
    folds=validation_folds(items,old_count);new_indices=[i for fold in folds for i in fold]
    validation=[items[i] for i in new_indices]
    require(len(validation)==120,'Need120 fully measured validation question groups')
    for row in validation:
        require(set(row['observed']) in (set(base.BUDGETS),{0}),'Missing full-budget validation labels')
    grid=[];best=None;selected_cache=None
    for family in ('counts','text'):
        for alpha in (10.,100.,1000.):
            oof={};probability={}
            for held in folds:
                held_set=set(held)
                model=base.fit([r for i,r in enumerate(items) if i not in held_set],family,alpha,budget_aware)
                for i in held:
                    oof[i]=base.predictions(model,items[i]['state'])
                    x=encode(base.canonical_state(items[i]['state']),model['encoder'])
                    probability[i]=float(np.clip(predict_head(model['stop_head'],x)[0],0,1))
            widths={'0':0.}
            for b in base.BUDGETS[1:]:
                residual=[abs(oof[i][b]['delta_correctness']-(items[i]['observed'][b][0]-items[i]['observed'][0][0]))
                          for i in new_indices if b in items[i]['observed']]
                widths[str(b)]=float(np.quantile(residual,.9,method='higher')) if len(residual)>=3 else 2.
            for risk in (0.,.1,.25):
                chosen=[base.choose(oof[i],list(items[i]['observed']),1536,.1,risk,widths) for i in new_indices]
                metrics=base.paired_metrics(validation,chosen)
                record={'feature_family':family,'ridge_alpha':alpha,'risk':risk,**metrics};grid.append(record)
                key=(metrics['selection_score'],-metrics['incremental_tokens'],risk,alpha,family=='counts')
                if best is None or key>best[0]:
                    best=(key,record,copy.deepcopy(widths));selected_cache=dict(probability)
    selected=best[1];model=base.fit(items,selected['feature_family'],selected['ridge_alpha'],budget_aware)
    model.update(risk=selected['risk'],widths=best[2]);thresholds=[]
    for threshold in (0.,.5,.65,.75,.85,.95,1.1):
        chosen=[0 if selected_cache[i]>=threshold else max(items[i]['observed']) for i in new_indices]
        thresholds.append({'threshold':threshold,**base.paired_metrics(validation,chosen)})
    threshold=max(thresholds,key=lambda r:(r['selection_score'],-r['incremental_tokens']))['threshold']
    manifest=json.loads((Path(collection)/'manifest.json').read_text())
    model.update(confidence_threshold=threshold,input_sha256=hashes,training_questions=[r['question_key'] for r in items],
        prices=list(base.PRICES),budgets=list(base.BUDGETS),answer_budget=4096,
        selection_note='Secondary full-cap1536/price.1 selection on new120 grouped-5-fold predictions; old200 fit-only.',
        uncertainty_note='Empirical success residual penalties; not calibrated Q confidence intervals.',
        source_sha256=digest(__file__),base_training_sha256=digest(base.__file__),
        solver_model=manifest['model'],sampling=manifest['run_config']['sampling'],
        pilotA_test_informed_design=True,B_or_C_test_outcomes_used=False)
    report={'training_questions':320,'validation_questions':120,'old_fit_only_questions':200,
        'budget_aware':budget_aware,'selection_cap':1536,'selection_price':.1,
        'selection_grid':grid,'selected':selected,'confidence_grid':thresholds,
        'fold_question_keys':[[items[i]['question_key'] for i in f] for f in folds],
        'old_question_keys':[r['question_key'] for r in items[:old_count]],
        'cv_role':'Training-only selection CV, not independent nested-CV confirmation.',
        'pilotA_test_informed_design':True,'B_or_C_test_outcomes_used':False,'input_sha256':hashes}
    return model,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('collection','additional-collection','output','report'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--budget-blind',action='store_true');args=parser.parse_args()
    model,report=train(args.collection,args.additional_collection,not args.budget_blind)
    for path,value in ((args.output,model),(args.report,report)):
        with Path(path).open('x') as handle:handle.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'training_questions':320,'validation_questions':120,'selected':report['selected'],
                      'B_or_C_test_outcomes_used':False}))


if __name__=='__main__':main()
