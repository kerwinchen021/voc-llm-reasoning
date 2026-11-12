"""Training-calibrated tail cost and explicit soft-utility Pareto control.

A reference selection is always reported, even though this formulation does not
have the former hard-constraint infeasibility fallback. No actual budget or
quality guarantee follows from these predictions.
"""
from __future__ import annotations
import json,time
import numpy as np
from scipy.special import expit,logit
from scripts.audit_compare_study import require
from scripts.batch_tail_cost import fit,predict as physical,batch_arrays,reference_indices
from scripts.batch_tail_allocator import candidate_plans
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,available
from scripts.joint_confidence_value_v3 import predict as value_predict


def fit_probability_calibration(items,predictions):
    result={}
    for action in ACTION_IDS:
        rows=[r for r in items if action in r['observed']]
        z=np.array([logit(np.clip(predictions[r['state']['problem_id']][action]['probability'],1e-6,1-1e-6)) for r in rows])
        y=np.array([r['observed'][action][0] for r in rows]);bias=0.
        for _ in range(30):
            p=expit(z+bias);step=(np.sum(p-y)+2*bias)/(np.sum(p*(1-p))+2)
            bias-=step
            if abs(step)<1e-10:break
        result[action]=float(bias)
    return dict(schema='action_logit_bias_v1',ridge=2.,logit_bias=result)


def calibrate(values,calibration):
    return [{a:{**v,'probability':float(expit(logit(np.clip(v['probability'],1e-6,1-1e-6))+calibration['logit_bias'][a]))} for a,v in row.items()} for row in values]


def cross_calibrate(items,predictions):
    calibrated={}
    for fold in range(4):
        fitting=[r for i,r in enumerate(items) if (i//8)%4!=fold]
        held=[r for i,r in enumerate(items) if (i//8)%4==fold]
        model=fit_probability_calibration(fitting,predictions)
        values=calibrate([predictions[r['state']['problem_id']] for r in held],model)
        calibrated.update({r['state']['problem_id']:v for r,v in zip(held,values)})
    return calibrated,fit_probability_calibration(items,predictions)


def token_samples(batches,predictions):
    rows=[]
    for b in batches:
        if b['kind']!='uniform':continue
        a=b['target_action_id']
        for q in b['queries']:
            if q['decision']['action_id']!=a:continue
            pid=q['state']['problem_id'];point=predictions[pid][a]['action_tokens'];actual=q['action_record']['cost']['generated_tokens']
            rows.append(dict(action=a,block=b['block_index'],predicted=point,actual=actual))
    return rows


def fit_token_tail(rows):
    result={}
    for a in ACTION_IDS:
        r=[z for z in rows if z['action']==a];require(len(r)>=8,'Too few eligible tail observations')
        p=np.array([z['predicted'] for z in r]);y=np.array([z['actual'] for z in r])
        result[a]=dict(ratio=max(1.,float(np.quantile(y/np.maximum(p,1),.9,method='higher'))),
            additive=max(0.,float(np.quantile(y-p,.9,method='higher'))),samples=len(r))
    return result


def inflate(values,tail):
    return [{a:{**v,'action_tokens':min(5632.,max(v['action_tokens'],v['action_tokens']*tail[a]['ratio'],v['action_tokens']+tail[a]['additive']))} for a,v in row.items()} for row in values]


def train_resources(batches,predictions):
    rows=token_samples(batches,predictions);blocks=sorted({b['block_index'] for b in batches});actual=batch_arrays(batches,predictions,'tail')[1]
    point=np.empty_like(actual);upper=np.empty_like(actual);token_covered=[];folds=[]
    for fold in range(4):
        held=set(blocks[fold::4]);fit_batches=[b for b in batches if b['block_index'] not in held]
        h=fit(fit_batches,predictions,'tail',True);tail=fit_token_tail([r for r in rows if r['block'] not in held])
        for i,b in enumerate(batches):
            if b['block_index'] not in held:continue
            vs=[predictions[q['state']['problem_id']] for q in b['queries']];plans=np.array([[ACTION_IDS.index(q['decision']['action_id']) for q in b['queries']]],np.int8)
            point[i]=physical(h,vs,plans)[0];upper[i]=physical(h,inflate(vs,tail),plans)[0]
        for r in rows:
            if r['block'] in held:
                t=tail[r['action']];bound=min(5632.,max(r['predicted']*t['ratio'],r['predicted']+t['additive']))
                token_covered.append((r['action'],r['actual']<=bound))
        folds.append(dict(held_blocks=sorted(held)))
    # Empirical positive residual after token-tail inflation, calibrated only on
    # grouped training predictions. Upstream OOF encoders are not nested here.
    margin=np.maximum(0,np.quantile(actual-upper,.9,axis=0,method='higher'))
    model=dict(schema='restart_risk_v1',point=fit(batches,predictions,'tail',True),token_tail=fit_token_tail(rows),
        residual_margin_seconds=margin.tolist(),tail_quantile=.9,
        training_diagnostics=dict(point_wall_rmse=float(np.sqrt(np.mean((point[:,0]-actual[:,0])**2))),
            inflated_wall_rmse=float(np.sqrt(np.mean((upper[:,0]-actual[:,0])**2))),
            upper_wall_coverage_before_margin=float(np.mean(actual[:,0]<=upper[:,0])),
            action_token_tail_coverage={a:float(np.mean([ok for action,ok in token_covered if action==a])) for a in ACTION_IDS},
            resource_folds=folds,whole_pipeline_nested=False),
        scope='Empirical grouped training calibration, not a coverage or physical-budget guarantee.')
    return model


def plan(values,states,model,*,price,tail_weight=.35,prefix_seconds=0.,feature_seconds=0.,controller_reserve_seconds=.2):
    started=time.perf_counter();require(len(values)==len(states) and 0<len(states)<=8 and 0<=price<=1 and 0<=tail_weight<=1,'Invalid utility plan')
    allowed=[[ACTION_IDS.index(a) for a in available(s)] for s in states]
    ref=[ACTION_IDS.index(REFERENCE) if ACTION_IDS.index(REFERENCE) in row else ACTION_IDS.index('STOP') for row in allowed]
    p=np.array([[v[a]['probability'] for a in ACTION_IDS] for v in values]);tail_values=inflate(values,model['token_tail'])
    reference=physical(model['point'],values,np.array([ref],np.int8))[0]+prefix_seconds
    overhead=prefix_seconds+feature_seconds+controller_reserve_seconds
    def evaluate(plans):
        success=p[np.arange(len(states))[None,:],plans].mean(1)
        mean=physical(model['point'],values,plans)+overhead
        upper=np.maximum(mean,physical(model['point'],tail_values,plans)+overhead+model['residual_margin_seconds'])
        risk=mean+tail_weight*(upper-mean)
        return success,success,risk
    plans,exact=candidate_plans(allowed,ref,evaluate,reference,256)
    success,_,risk=evaluate(plans);utility=success-price*(risk/np.maximum(reference,.001)).mean(1)
    combined=(risk/np.maximum(reference,.001)).sum(1)
    order=np.lexsort((np.arange(len(plans)),combined,-utility));i=int(order[0]);chosen=plans[i]
    mean=physical(model['point'],values,plans[[i]])[0]+overhead
    upper=np.maximum(mean,physical(model['point'],tail_values,plans[[i]])[0]+overhead+model['residual_margin_seconds'])
    metadata=dict(policy='restart_risk_soft_utility_v1',price=price,tail_weight=tail_weight,search_exact=exact,candidate_plans=len(plans),
        reference_actions=[ACTION_IDS[j] for j in ref],reference_selected=bool(np.array_equal(chosen,ref)),
        reference_action_fraction=float(np.mean(chosen==np.array(ref))),fallback=False,
        hard_caps_enforced=False,hard_quality_floor_enforced=False,predicted_accuracy=float(success[i]),
        predicted_reference_accuracy=float(p[np.arange(len(states)),ref].mean()),risk_adjusted_utility=float(utility[i]),
        predicted_upper_batch_seconds=float(upper[0]),predicted_upper_mean_latency_seconds=float(upper[1]),
        known_prefix_seconds=prefix_seconds,paid_feature_seconds=feature_seconds,controller_reserve_seconds=controller_reserve_seconds,
        scope='Soft money/time utility with empirical tail-risk penalty; reference choices are retained and reported. Real efficiency requires held-out measurement.')
    resources=dict(batch_seconds=float(mean[0]),mean_latency_seconds=float(mean[1]))
    return [ACTION_IDS[j] for j in chosen],resources,metadata


def choose(value_model,cost_model,states,embeddings,**kwargs):
    values=[value_predict(value_model,s.to_dict(),e) for s,e in zip(states,embeddings)]
    values=calibrate(values,cost_model['probability_calibration'])
    actions,resources,meta=plan(values,states,cost_model,**kwargs)
    resources['gpu_usd_per_query']=resources['batch_seconds']*value_model['gpu_usd_per_hour']/3600/len(states)
    return actions,values,resources,meta
