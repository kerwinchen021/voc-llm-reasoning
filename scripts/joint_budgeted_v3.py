"""Development allocator: best predicted quality under dollar AND latency caps.

The frozen v2 study is unchanged. Unlike its guarded mode, budgeted mode may
accept a predicted quality decrease to satisfy its paid resource constraints.
"""
import math
import numpy as np
from scripts.audit_compare_study import require
from scripts.joint_actions_v2 import ACTION_IDS,RESOURCE_FIELDS,available,plan_arrays
from scripts.joint_confidence_value_v3 import predict


def choose(model,states,embeddings,*,mode='budgeted',cost_ratio=1.,latency_ratio=1.,quality_risk=.1,
           resource_risk=.25,min_quality_gain=0.,prefix_seconds=0.,feature_seconds=0.,
           controller_reserve_seconds=.25,prune=True,disabled=()):
    require(mode in ('guarded','budgeted','utility','token_only','accuracy_only'),'Unknown policy')
    require(len(states)==len(embeddings),'States and causal features differ')
    params=np.array([cost_ratio,latency_ratio,quality_risk,resource_risk,min_quality_gain,
        prefix_seconds,feature_seconds,controller_reserve_seconds],float)
    require(np.isfinite(params).all() and (params[:2]>0).all() and (params[2:]>=0).all(),'Invalid constraints')
    for head in model['resource_heads'].values():
        require(len(head)==len(RESOURCE_FIELDS) and np.isfinite(head).all() and (np.array(head)>=0).all(),
            'Pruning requires registered nonnegative monotone resource heads')
    values=[predict(model,s.to_dict(),e) for s,e in zip(states,embeddings)]
    indices,success,lower,x,references=plan_arrays(states,values,model.get('gain_error_radius',{}),quality_risk,prune,disabled)
    ref_indices=[ACTION_IDS.index(a) for a in references]
    ref=int(np.flatnonzero((indices==ref_indices).all(axis=1))[0])
    wall=np.maximum(.001,x@np.array(model['resource_heads']['action_wall_seconds']))
    latency=np.minimum(wall,np.maximum(.001,x@np.array(model['resource_heads']['action_mean_latency_seconds'])))
    base_wall=prefix_seconds+wall[ref];base_lat=prefix_seconds+latency[ref]
    overhead=prefix_seconds+feature_seconds+controller_reserve_seconds
    full_wall=wall+overhead;full_lat=latency+overhead
    rate=float(model['gpu_usd_per_hour']);require(np.isfinite(rate) and rate>0,'Require verified GPU price')
    dollars=full_wall*rate/3600/len(states);margin=model.get('resource_difference_radius_seconds',{})
    feasible=(full_wall+resource_risk*margin.get('wall',0.)<=base_wall*cost_ratio+1e-10)&(
        full_lat+resource_risk*margin.get('latency',0.)<=base_lat*latency_ratio+1e-10)
    if mode in ('guarded','budgeted'):
        if mode=='guarded':feasible&=lower>=success[ref]+min_quality_gain-1e-12
        eligible=np.flatnonzero(feasible);score=lower
    else:
        eligible=np.arange(len(x));score=success.copy()
        if mode=='utility':score-=.1*dollars/.001+.05*full_lat/30
        if mode=='token_only':score-=.1*x[:,1]
    fallback=len(eligible)==0
    if fallback:best=ref
    else:
        a=np.round(score[eligible],12);eligible=eligible[a==a.max()]
        cost=np.round(full_wall[eligible]/max(base_wall,.001)+full_lat[eligible]/max(base_lat,.001),12)
        eligible=eligible[cost==cost.min()]
        best=int(eligible[np.argmin(x[eligible,1])])
    actions=[ACTION_IDS[int(i)] for i in indices[best]]
    resource={'batch_seconds':float(full_wall[best]),'mean_latency_seconds':float(full_lat[best]),
        'gpu_usd_per_query':float(dollars[best])}
    meta={'mode':mode,'candidate_plans':len(x),'unpruned_available_plans':math.prod(len([a for a in available(s) if a not in disabled]) for s in states),
        'pruning':'Componentwise predicted probability/risk/token/call/tool dominance; reference retained.',
        'fallback':fallback,'fallback_may_exceed_requested_caps':bool(fallback and not feasible[best]),
        'predicted_constraints_feasible':bool(feasible[best]),'reference_actions':references,
        'reference_predicted_accuracy':float(success[ref]),'predicted_accuracy':float(success[best]),
        'risk_adjusted_predicted_accuracy':float(lower[best]),
        'predicted_cost_cap_usd_per_query':float(base_wall*cost_ratio*rate/3600/len(states)),
        'predicted_mean_latency_cap_seconds':float(base_lat*latency_ratio),
        'known_prefix_seconds':prefix_seconds,'paid_feature_seconds':feature_seconds,
        'controller_reserve_seconds':controller_reserve_seconds,'disabled_actions':list(disabled),
        'constraint_scope':'Only guarded/budgeted enforce predictive cost/time caps. Budgeted has no reference-accuracy floor; utility/token/accuracy modes use unconstrained scores. Actual accuracy and overhead require fresh measurement.'}
    return actions,values,resource,meta
