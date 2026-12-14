"""Training-only nested CV with shared price-independent action penalties.

Old unblinded tests motivated this design but are never loaded here. Outer CV
is development evidence, not an independent confirmation. Empirical success
penalties and mean-minus-SE model selection are heuristics, not guarantees.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from voc_controller.gain_model import GainCostController, fit_heads
from voc_controller.pipeline import new_output, write_json
from voc_controller.state import ACTIONS, State
from voc_controller.train_gain import PENALTIES, load_training
from voc_controller.tradeoff import mixture_accuracy

ALPHAS=(.1,1.,10.,100.,1000.)
MULTIPLIERS=(0.,.1,.25,.5,1.)
PRIMARY=.1


def question_folds(items, count, salt):
    require(len(items)>=count>=2,'Insufficient question groups')
    keys=[' '.join(r['state']['question'].split()) for r in items]
    require(len(set(keys))==len(keys),'Duplicate questions across folds')
    order=sorted(range(len(items)),key=lambda i:hashlib.sha256(
        ('42:'+salt+':'+keys[i]).encode()).hexdigest())
    return [order[j::count] for j in range(count)]


def predict(artifact, items):
    model=GainCostController(artifact)
    return [model.predictions(State.from_dict(r['state']),r['eligible']) for r in items]


def out_of_fold(items,family,alpha,count):
    folds=question_folds(items,count,'inner');predictions=[None]*len(items)
    for held in folds:
        excluded=set(held)
        fitting=[{**r,'partition':'train'} for i,r in enumerate(items) if i not in excluded]
        artifact=fit_heads(fitting,family,alpha)
        for i,p in zip(held,predict(artifact,[items[i] for i in held])): predictions[i]=p
    require(all(p is not None for p in predictions),'OOF membership incomplete')
    return predictions


def success_penalties(items,predictions):
    residuals=defaultdict(list)
    for row,values in zip(items,predictions):
        reference='CONTINUE' if 'CONTINUE' in values else 'STOP'
        for action in values:
            if action==reference:continue
            estimate=values[action]['probability']-values[reference]['probability']
            target=row['observed'][action][0]-row['observed'][reference][0]
            residuals[action].append(abs(estimate-target))
    widths={a:float(np.quantile(v,.9,method='higher')) for a,v in residuals.items() if v}
    widths['CONTINUE']=0.
    return widths,{a:len(v) for a,v in residuals.items()}


def select_action(values,widths,multiplier,penalty):
    reference='CONTINUE' if 'CONTINUE' in values else 'STOP'
    utility={a:p['probability']-penalty*p['tokens']/1024 for a,p in values.items()}
    scores={a:u-utility[reference]-multiplier*widths.get(a,2.)
            for a,u in utility.items() if a!=reference}
    challengers=[a for a in scores if scores[a]>1e-12]
    return max(challengers,key=scores.get) if challengers else reference


def replay(items,predictions,widths,multiplier,penalty):
    rows=[]
    for row,values in zip(items,predictions):
        action=select_action(values,widths,multiplier,penalty)
        reference='CONTINUE' if 'CONTINUE' in row['eligible'] else 'STOP'
        prefix=len(row['state']['reasoning'])
        accuracy,tokens,_=row['observed'][action]
        ra,rt,_=row['observed'][reference]
        rows.append({'state_id':row['state_id'],'question_key':' '.join(row['state']['question'].split()),
            'penalty':penalty,'action':action,'accuracy':accuracy,'full_generated_tokens':prefix+1024*tokens,
            'reference_accuracy':ra,'reference_tokens':prefix+1024*rt,
            'predicted_action_tokens':values[action]['tokens']})
    return rows


def metrics(rows,penalty):
    accuracy=np.asarray([r['accuracy'] for r in rows]);tokens=np.asarray([r['full_generated_tokens'] for r in rows])
    reference_accuracy=np.asarray([r['reference_accuracy'] for r in rows]);reference_tokens=np.asarray([r['reference_tokens'] for r in rows])
    difference=accuracy-reference_accuracy-penalty*(tokens-reference_tokens)/1024
    se=float(np.std(difference,ddof=1)/np.sqrt(len(rows))) if len(rows)>1 else 0.
    return {'questions':len(rows),'accuracy':float(accuracy.mean()),'full_generated_tokens':float(tokens.mean()),
        'reference_accuracy':float(reference_accuracy.mean()),'reference_tokens':float(reference_tokens.mean()),
        'accuracy_change_pp':float(100*(accuracy-reference_accuracy).mean()),
        'token_saving_percent':float(100*(1-tokens.mean()/reference_tokens.mean())),
        'paired_utility_difference':float(difference.mean()),'empirical_difference_se':se,
        'selection_score_mean_minus_se':float(difference.mean()-se),
        'action_counts':dict(Counter(r['action'] for r in rows))}


def select_configuration(items,fold_count):
    grid=[];best=None
    for family in ('counts','text'):
        for alpha in ALPHAS:
            predictions=out_of_fold(items,family,alpha,fold_count)
            widths,support=success_penalties(items,predictions)
            for multiplier in MULTIPLIERS:
                summary=metrics(replay(items,predictions,widths,multiplier,PRIMARY),PRIMARY)
                record={'feature_family':family,'ridge_alpha':alpha,'multiplier':multiplier,**summary}
                grid.append(record)
                key=(summary['selection_score_mean_minus_se'],-summary['full_generated_tokens'],
                     multiplier,alpha,family=='counts')
                if best is None or key>best[0]:best=(key,record,widths,support)
    return {'selected':best[1],'success_penalties':best[2],'penalty_support':best[3],
            'inner_folds':fold_count,'selection_grid':grid}


def fit_selected(items,selection):
    choice=selection['selected']
    artifact=fit_heads([{**r,'partition':'train'} for r in items],choice['feature_family'],choice['ridge_alpha'])
    supported=selection['penalty_support']
    artifact['heads']={a:h for a,h in artifact['heads'].items()
                       if a in ('STOP','CONTINUE') or supported.get(a,0)>=3}
    artifact.update(fallback='CONTINUE',risk_width={a:selection['success_penalties'].get(a,2.) for a in artifact['heads']},
                    risk_multiplier=choice['multiplier'])
    artifact['risk_width']['CONTINUE']=0.
    return artifact


def spending_gate(items,rows):
    summary=metrics(rows,PRIMARY);costs=[];accuracies=[]
    for action in ACTIONS:
        chosen=[action if action in r['eligible'] else 'STOP' for r in items]
        costs.append([float(np.mean([len(r['state']['reasoning'])+1024*r['observed'][a][1] for r,a in zip(items,chosen)]))])
        accuracies.append([float(np.mean([r['observed'][a][0] for r,a in zip(items,chosen)]))])
    envelope=mixture_accuracy([{'name':a,'mean_full_generated_tokens':c[0],'accuracy':p[0]}
                               for a,c,p in zip(ACTIONS,costs,accuracies)],summary['full_generated_tokens'])
    gap=summary['accuracy']-envelope if envelope is not None else None
    checks={'saving_at_least_10_percent':summary['token_saving_percent']>=10-1e-10,
            'accuracy_loss_at_most_2_pp':summary['accuracy_change_pp']>=-2-1e-10,
            'nonnegative_paired_utility':summary['paired_utility_difference']>=-1e-12,
            'positive_gap_above_fixed_mixtures':gap is not None and gap>1e-12}
    return {'passed':all(checks.values()),'checks':checks,'outer_cv_primary':summary,
            'matched_budget_gap_vs_four_fixed_mixtures':gap,
            'note':'Predeclared engineering spending gate on training-side nested CV; not a statistical guarantee or independent test result.'}


def train(sources,output):
    started=time.perf_counter();items,manifests,hashes=load_training(sources)
    require(len(items)>=40,'Need at least40 training questions for nested CV')
    destination=new_output(output);outer=question_folds(items,5,'outer');records=[];fold_reports=[]
    for number,held in enumerate(outer):
        excluded=set(held);fitting=[r for i,r in enumerate(items) if i not in excluded];testing=[items[i] for i in held]
        selection=select_configuration(fitting,4);artifact=fit_selected(fitting,selection)
        predictions=predict(artifact,testing)
        fold_rows=[]
        for penalty in PENALTIES:
            fold_rows+=replay(testing,predictions,artifact['risk_width'],artifact['risk_multiplier'],penalty)
        for row in fold_rows:row['outer_fold']=number
        records+=fold_rows
        fold_reports.append({'fold':number,'fit_ids':[r['state_id'] for r in fitting],
            'held_ids':[r['state_id'] for r in testing],'selected':selection['selected']})
        print(json.dumps({'outer_fold_completed':number,'held_questions':len(held)}),flush=True)
    order={r['state_id']:i for i,r in enumerate(items)}
    primary=sorted((r for r in records if r['penalty']==PRIMARY),key=lambda r:order[r['state_id']])
    gate=spending_gate(items,primary)
    selection=select_configuration(items,5);artifact=fit_selected(items,selection)
    base={'schema_version':2,'fixture_only':all(m['fixture_only'] for m in manifests),'seconds_weight':0.,
        'feature_names':[],'training_questions':sorted(' '.join(r['state']['question'].split()) for r in items),
        'validation_questions':[],'collection_manifest':manifests[-1],
        'collection_manifest_role':'Inference reference; all training sources and nested folds retained.',
        'training_sources':manifests,'input_sha256':hashes,'seed':42,
        'hyperparameters':{k:selection['selected'][k] for k in ('feature_family','ridge_alpha','multiplier')},
        'selection':{'method':'5 outer folds;4 inner folds; final5 inner folds; mean-minus-SE atλ=.1',
                     'shared_across_prices':True,'test_outcomes_used':False},
        'uncertainty_note':'Price-independent empirical success-discrepancy score offsets. lower/upper/std are not calibrated Q confidence bounds.',
        'risk_width_scope':'relative_success_score_penalty_not_utility_interval','trained_actions':list(artifact['heads'])}
    models={};paths=[]
    for penalty in PENALTIES:
        model={**copy.deepcopy(base),**copy.deepcopy(artifact),'penalty':penalty,
               'policy_name':f'VoC_Crossfit_lambda_{penalty:g}'}
        filename=f'crossfit-{penalty:g}.json';write_json(destination/filename,model)
        models[filename]=digest(destination/filename);paths.append(filename)
    # Invariance check concerns fixed predicted costs, never a realized-cost claim.
    model_objects=[GainCostController(json.loads((destination/p).read_text())) for p in paths]
    for item in items:
        costs=[]
        for model in model_objects:
            action,pred=model.choose(State.from_dict(item['state']),item['eligible'])
            costs.append(pred[action]['tokens'])
        require(all(a+1e-8>=b for a,b in zip(costs,costs[1:])),'Predicted cost is not monotone with price')
    (destination/'outer-cv-choices.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    write_json(destination/'selection.json',selection)
    report={'questions':len(items),'outer_folds':fold_reports,'primary_penalty':PRIMARY,'spending_gate':gate,
        'by_price':{f'{p:g}':metrics([r for r in records if r['penalty']==p],p) for p in PENALTIES},
        'predicted_cost_monotonic_on_training_states':True,'test_outcomes_used':False,
        'prior_unblinded_results_informed_design':True,'source_sha256':digest(__file__),'input_sha256':hashes,
        'note':__doc__+' All100/200 development questions may be used by the new procedure; the old70/30 protocol remains unchanged in its own archive.'}
    write_json(destination/'nested-cv.json',report)
    write_json(destination/'registry.json',{'models':models,'model_paths':paths,'input_sha256':hashes,
        'total_unique_questions':len(items),'cpu_fit_wall_s':time.perf_counter()-started,
        'test_outcomes_used':False,'primary_penalty':PRIMARY,'shared_heads_across_prices':True,
        'source_sha256':digest(__file__),'spending_gate_passed':gate['passed']})
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',required=True,nargs='+');parser.add_argument('--output',required=True)
    args=parser.parse_args();report=train(args.inputs,args.output)
    print(json.dumps({'questions':report['questions'],'spending_gate':report['spending_gate']},indent=2))


if __name__=='__main__':main()
