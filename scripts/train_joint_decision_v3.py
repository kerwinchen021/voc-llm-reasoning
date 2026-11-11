"""Training-only frozen-head feature experiment with unchanged paired labels."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

from scripts.audit_compare_study import digest,require
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,RESOURCE_FIELDS,fit_resources,resource_features
from scripts.joint_confidence_value_v3 import VALUE_FAMILIES,fit_value,predict
from scripts.joint_budgeted_v3 import choose
from voc_controller.pipeline import read_jsonl
from voc_controller.state import State

ALPHAS=(10.,100.,1000.)


def folds(items,old_count,blocks,n):
    require(len(blocks)>=n,'Too few question blocks for grouped validation')
    order=sorted(blocks,key=lambda b:hashlib.sha256(('joint-v2-fold:'+items[old_count+8*b]['question_key']).encode()).hexdigest())
    return [order[j::n] for j in range(n)]


def positions(old_count,blocks):
    return [*range(old_count),*(old_count+8*b+i for b in sorted(blocks) for i in range(8))]


def scores(items,predictions,ids):
    probability=[];gain=[];tokens=[]
    for i in ids:
        row=items[i];observed=row['observed'];p=predictions[row['state']['problem_id']]
        ref=REFERENCE if REFERENCE in observed else 'STOP'
        probability.append(np.mean([(p[b]['probability']-v[0])**2 for b,v in observed.items()]))
        tokens.append(np.mean([((p[b]['action_tokens']/1024-v[1])**2+(p[b]['submitted_tokens']/1024-v[2])**2)/2 for b,v in observed.items()]))
        differences=[((p[b]['probability']-p[ref]['probability'])-(v[0]-observed[ref][0]))**2
            for b,v in observed.items() if b!=ref]
        gain.append(np.mean(differences) if differences else 0.)
    a,b,c=(float(np.mean(v)) for v in (probability,gain,tokens))
    return {'probability_mse':a,'relative_gain_mse':b,'action_tokens_k_mse':c,
        'selection_score':a+.5*b+.01*c}


def select_value(items,embeddings,old_count,blocks,n,batches,gpu_rate):
    grid=[];cache={};partitions=folds(items,old_count,blocks,n)
    held_ids=[old_count+8*b+i for b in blocks for i in range(8)]
    for family in VALUE_FAMILIES:
        for alpha in ((.01,.1,1.) if family.startswith('kernel_math_') else ALPHAS):
            predicted={};policy=[]
            for held in partitions:
                fitting=sorted(set(blocks)-set(held));ids=positions(old_count,fitting)
                model=fit_value([items[i] for i in ids],embeddings[ids],family,alpha)
                # Resource/risk calibration has its own cross-fitting, entirely
                # inside the inner fitting partition; held policy labels stay out.
                calibration={}
                for calibration_held in folds(items,old_count,fitting,2):
                    sub=positions(old_count,set(fitting)-set(calibration_held))
                    submodel=fit_value([items[i] for i in sub],embeddings[sub],family,alpha)
                    for block in calibration_held:
                        for i in range(old_count+8*block,old_count+8*(block+1)):
                            calibration[items[i]['state']['problem_id']]=predict(submodel,items[i]['state'],embeddings[i])
                train_batches=[q for q in batches if q['block_index'] in fitting]
                fresh=[old_count+8*b+i for b in fitting for i in range(8)]
                attach_resources(model,train_batches,calibration,items,fresh,gpu_rate)
                for block in held:
                    locations=list(range(old_count+8*block,old_count+8*(block+1)))
                    states=[State.from_dict(items[i]['state']) for i in locations]
                    evidence=next(q for q in batches if q['block_index']==block)
                    feature_s=evidence['feature_stage']['wall_seconds'] if model['encoder']['family']=='semantic_math' or model.get('requires_frozen_features',False) else 0.
                    feature_s+=model.get('head_projection_reserve_seconds',0.)
                    actions,values,resources,meta=choose(model,states,embeddings[locations],quality_risk=.1,resource_risk=.25,
                        prefix_seconds=evidence['prefix_wall_seconds'],feature_seconds=feature_s)
                    quality=[];reference=[];tokens=[]
                    for i,action,value in zip(locations,actions,values):
                        predicted[items[i]['state']['problem_id']]=value
                        observed=items[i]['observed'];ref=REFERENCE if REFERENCE in observed else 'STOP'
                        quality.append(observed[action][0]);reference.append(observed[ref][0])
                        tokens.append(len(items[i]['state']['reasoning'])+1024*observed[action][1])
                    policy.append({'block':block,'mc_accuracy':float(np.mean(quality)),
                        'reference_mc_accuracy':float(np.mean(reference)),'full_tokens':float(np.mean(tokens)),
                        'fallback':meta['fallback']})
            row={'feature_family':family,'ridge_alpha':alpha,**scores(items,predicted,held_ids),
                'policy_mc_accuracy':float(np.mean([q['mc_accuracy'] for q in policy])),
                'reference_mc_accuracy':float(np.mean([q['reference_mc_accuracy'] for q in policy])),
                'policy_full_tokens':float(np.mean([q['full_tokens'] for q in policy])),
                'fallback_fraction':float(np.mean([q['fallback'] for q in policy])),
                'feature_complexity_rank':0 if family=='counts_math' else 2 if 'head_confidence' in family else 1}
            grid.append(row);cache[family,alpha]=predicted
    # The deployment goal, rather than global probability MSE, selects the
    # candidate. All comparisons here use TRAINING-side counterfactual outcomes.
    chosen=min(grid,key=lambda r:(-r['policy_mc_accuracy'],r['policy_full_tokens'],r['feature_complexity_rank'],
        r['selection_score'],VALUE_FAMILIES.index(r['feature_family']),-r['ridge_alpha']))
    return chosen,cache[chosen['feature_family'],chosen['ridge_alpha']],grid


def gain_radii(items,predicted,ids):
    residual={a:[] for a in ACTION_IDS if a!=REFERENCE}
    for i in ids:
        observed=items[i]['observed'];ref=REFERENCE if REFERENCE in observed else 'STOP'
        p=predicted[items[i]['state']['problem_id']]
        for b in observed:
            if b!=ref:residual[b].append(abs((p[b]['probability']-p[ref]['probability'])-(observed[b][0]-observed[ref][0])))
    return {**{b:float(np.quantile(v,.8,method='higher')) if v else 1. for b,v in residual.items()},REFERENCE:0.}


def action_resource(heads,batch,predictions,budgets=None):
    states=[State.from_dict(q['state']) for q in batch['queries']]
    values=[predictions[s.problem_id] for s in states]
    budgets=budgets if budgets is not None else [q['decision']['action_id'] for q in batch['queries']]
    x=resource_features(values,budgets)
    wall=max(.001,float(x@np.array(heads['action_wall_seconds'])))
    latency=min(wall,max(.001,float(x@np.array(heads['action_mean_latency_seconds']))))
    return np.array([wall,latency])


def resource_radii(batches,predictions):
    blocks=sorted({b['block_index'] for b in batches});errors=[]
    reference={(b['block_index'],b['repeat']):b for b in batches if b['kind']=='uniform' and b['target_action_id']==REFERENCE}
    for held in blocks:
        heads=fit_resources([b for b in batches if b['block_index']!=held],predictions)
        for batch in (b for b in batches if b['block_index']==held):
            ref=reference[held,batch['repeat']]
            actual=np.array([batch['action_wall_seconds']-ref['action_wall_seconds'],
                np.mean([q['latency_seconds'] for q in batch['queries']])-np.mean([q['latency_seconds'] for q in ref['queries']])])
            estimated=action_resource(heads,batch,predictions)-action_resource(heads,ref,predictions)
            errors.append(actual-estimated)
    q=np.maximum(0,np.quantile(errors,.8,axis=0,method='higher'))
    return {'wall':float(q[0]),'latency':float(q[1])}


def attach_resources(model,batches,predicted,items,ids,gpu_rate):
    model.update(resource_heads=fit_resources(batches,predicted),resource_feature_names=list(RESOURCE_FIELDS),
        gain_error_radius=gain_radii(items,predicted,ids),
        resource_difference_radius_seconds=resource_radii(batches,predicted),gpu_usd_per_hour=gpu_rate)
    return model


def train(package,old_training,output,gpu_rate):
    package,old_training,output=map(Path,(package,old_training,output));output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((package/'manifest.json').read_text());require(manifest['status']=='complete' and
        manifest['purpose']=='joint_voc_v2_training','Require complete training-only collection')
    old=json.loads(old_training.read_text())['items'];new=json.loads((package/'new-training-items.json').read_text());items=old+new
    require(len(new)%8==0 and len(new)>=64 and len({r['question_key'] for r in items})==len(items),'Invalid training groups')
    embeddings=np.r_[np.load(package/'old-features.npy',allow_pickle=False),np.load(package/'new-features.npy',allow_pickle=False)]
    require(embeddings.shape==(len(items),1032) and embeddings.dtype==np.float32 and np.isfinite(embeddings).all(),'Invalid cached/new causal features')
    batches=read_jsonl(package/'resource-batches.jsonl');old_count=len(old);blocks=list(range(len(new)//8))
    for batch in batches:
        b=batch['block_index'];require([q['state']['problem_id'] for q in batch['queries']]==
            [r['state']['problem_id'] for r in new[8*b:8*(b+1)]],'Resource and value groups differ')
    nested={};reports=[];policy_rows=[];resource_errors=[]
    for held in folds(items,old_count,blocks,4):
        fitting=sorted(set(blocks)-set(held));selected,inner,_=select_value(items,embeddings,old_count,fitting,3,batches,gpu_rate)
        ids=positions(old_count,fitting)
        model=fit_value([items[i] for i in ids],embeddings[ids],selected['feature_family'],selected['ridge_alpha'])
        train_batches=[b for b in batches if b['block_index'] in fitting]
        fresh_ids=[old_count+8*b+i for b in fitting for i in range(8)]
        attach_resources(model,train_batches,inner,items,fresh_ids,gpu_rate)
        for block in held:
            locations=list(range(old_count+8*block,old_count+8*(block+1)))
            states=[State.from_dict(items[i]['state']) for i in locations]
            evidence=next(b for b in batches if b['block_index']==block)
            feature_seconds=evidence['feature_stage']['wall_seconds'] if model['encoder']['family']=='semantic_math' or model.get('requires_frozen_features',False) else 0.
            feature_seconds+=model.get('head_projection_reserve_seconds',0.)
            bs,values,predicted,meta=choose(model,states,embeddings[locations],quality_risk=.1,resource_risk=.25,
                prefix_seconds=evidence['prefix_wall_seconds'],feature_seconds=feature_seconds)
            for i,value in zip(locations,values):nested[items[i]['state']['problem_id']]=value
            label=[];reference=[];token=[];ref_token=[]
            for i,budget in zip(locations,bs):
                observed=items[i]['observed'];ref=REFERENCE if REFERENCE in observed else 'STOP'
                label.append(observed[budget][0]);reference.append(observed[ref][0])
                token.append(len(items[i]['state']['reasoning'])+1024*observed[budget][1])
                ref_token.append(len(items[i]['state']['reasoning'])+1024*observed[ref][1])
            policy_rows.append({'block':block,'held_question_keys':[items[i]['question_key'] for i in locations],
                'action_ids':bs,'empirical_mc_accuracy':float(np.mean(label)),'fixed512_empirical_mc_accuracy':float(np.mean(reference)),
                'full_token_mean':float(np.mean(token)),'fixed512_full_token_mean':float(np.mean(ref_token)),
                'predicted_resources':predicted,'decision':meta,
                'scope':'Held-out TRAINING block with MC labels; mixed-plan physical cost/latency is not newly measured.'})
            for batch in (b for b in batches if b['block_index']==block):
                actual=np.array([batch['action_wall_seconds'],np.mean([q['latency_seconds'] for q in batch['queries']])])
                resource_errors.append(action_resource(model['resource_heads'],batch,nested)-actual)
        reports.append({'held_blocks':held,'held_question_keys':[items[old_count+8*b+i]['question_key'] for b in held for i in range(8)],'selected':selected})
        print(json.dumps({'nested_outer_complete':len(reports),'old_fit_only_questions':old_count}),flush=True)
    selected,oof,grid=select_value(items,embeddings,old_count,blocks,4,batches,gpu_rate)
    model=fit_value(items,embeddings,selected['feature_family'],selected['ridge_alpha'])
    fresh_ids=list(range(old_count,len(items)));attach_resources(model,batches,oof,items,fresh_ids,gpu_rate)
    source_files=('scripts/joint_value_v2.py','scripts/joint_actions_v2.py','scripts/train_joint_decision_v3.py','scripts/joint_budgeted_v3.py','scripts/joint_confidence_value_v3.py','scripts/joint_boosted_value_v3.py','scripts/frozen_head_confidence.py')
    model.update(solver_model=manifest['model'],sampling=manifest['run_config']['sampling'],
        training_question_count=len(items),old_fit_only_questions=old_count,new_training_questions=len(new),
        training_source_sha256={p:digest(p) for p in source_files},
        risk_scope='Empirical grouped OOF error penalties; no universal noninferiority or actual resource guarantee.',
        resource_scope='Remaining action GPU wall and mean latency; observed prefix/features/controller charged separately at deployment.',
        head_projection_metadata=manifest['head_projection_metadata'],
        deployment_policy='joint_budgeted_v3',training_feature_width=1032,
        selection_objective='Highest held TRAINING MC accuracy under predicted resource caps; exact-token then feature-overhead tie break. Resources and risk calibrated without inner-held labels.')
    values=np.array([r['empirical_mc_accuracy']-r['fixed512_empirical_mc_accuracy'] for r in policy_rows])
    model_inputs=[old_training,package/'new-training-items.json',package/'old-features.npy',package/'new-features.npy',package/'resource-batches.jsonl']
    report={'selected':selected,'selection_grid':grid,'nested_outer_folds':reports,'nested_training_blocks':policy_rows,
        'nested_prediction_scores':scores(items,nested,fresh_ids),
        'nested_mc_accuracy':float(np.mean([r['empirical_mc_accuracy'] for r in policy_rows])),
        'nested_fixed512_mc_accuracy':float(np.mean([r['fixed512_empirical_mc_accuracy'] for r in policy_rows])),
        'nested_accuracy_gain_mean':float(values.mean()),'nested_accuracy_gain_block_se':float(values.std(ddof=1)/np.sqrt(len(values))),
        'nested_full_token_saving_percent':float(100*(1-np.mean([r['full_token_mean'] for r in policy_rows])/np.mean([r['fixed512_full_token_mean'] for r in policy_rows]))),
        'nested_resource_action_rmse_seconds':np.sqrt(np.mean(np.array(resource_errors)**2,axis=0)).tolist(),
        'training_questions':len(items),'old_fit_only_questions':old_count,'new_outer_validation_questions':len(new),
        'independent_evaluation_labels_used_for_fitting':False,'input_sha256':{str(p):digest(p) for p in model_inputs},
        'no_new_mixed_plan_physical_measurements_from_cross_validation':True,
        'scope':'Training-only DECISION-FOCUSED frozen-head development. Budgeted allocation without reference-accuracy floor; actual mixed-plan resources and model accuracy require fresh confirmation. Frozen v2 study unchanged.'}
    (output/'controller.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return model,report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('package','old-training','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--gpu-rate',type=float,required=True);args=parser.parse_args()
    require(np.isfinite(args.gpu_rate) and args.gpu_rate>0,'Require verified positive GPU rate')
    _,r=train(args.package,args.old_training,args.output,args.gpu_rate)
    print(json.dumps({'training_complete':True,'selected':r['selected'],'nested_accuracy_gain':r['nested_accuracy_gain_mean']}))
