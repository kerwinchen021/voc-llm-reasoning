"""Joint quality-protected control over stopping, continuation, verify and restart.

Componentwise pruning preserves optima of the registered nonnegative resource
model. This does not imply dominance in actual outcomes or actual resource use.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import nnls

from scripts.audit_compare_study import require
from scripts.budget_gain import canonical_state
from scripts.joint_value_v2 import FAMILIES,RICH_FIELDS,rich_features,vector
from voc_controller.gain_model import fit_encoder,ridge,predict_head
from voc_controller.state import eligible

ACTION_IDS=('STOP','CONTINUE128','CONTINUE512','CONTINUE1536','VERIFY512','RESTART512')
SPECS={'STOP':('STOP',0),'CONTINUE128':('CONTINUE',128),'CONTINUE512':('CONTINUE',512),
       'CONTINUE1536':('CONTINUE',1536),'VERIFY512':('VERIFY',512),'RESTART512':('RESTART',512)}
REFERENCE='CONTINUE512'
VALUE_FAMILIES=(*FAMILIES,'kernel_math_4','kernel_math_8')
RESOURCE_FIELDS=('intercept','mean_generated_tokens_k','max_generated_tokens_k',
    'mean_submitted_tokens_k','max_submitted_tokens_k','mean_inference_calls','verify_fraction')
_KERNEL_CACHE=[None,None]


def kernel(left,right,bandwidth):
    distance=np.maximum(0.,np.sum(left*left,axis=1)[:,None]+np.sum(right*right,axis=1)[None,:]-2*left@right.T)
    return np.exp(-distance/(2*bandwidth*bandwidth))


def fit_kernel_head(gram,targets,ids,alpha):
    k=gram[np.ix_(ids,ids)];column=k.mean(axis=0);grand=float(k.mean())
    centered=k-k.mean(axis=1)[:,None]-column[None,:]+grand
    intercept=targets.mean(axis=0)
    dual=np.linalg.solve(centered+alpha*np.eye(len(ids)),targets-intercept)
    return {'indices':list(ids),'column_mean':column.tolist(),'grand_mean':grand,
        'dual':dual.tolist(),'intercept':intercept.tolist()}


def kernel_head(head,similarity):
    k=similarity[head['indices']]
    centered=k-k.mean()-np.asarray(head['column_mean'])+head['grand_mean']
    return centered@np.asarray(head['dual'])+np.asarray(head['intercept'])


def available(state):
    return [name for name,(action,budget) in SPECS.items()
        if action in eligible(state,max(1,budget),4096,[action])]


def fit_value(items,embeddings,family,alpha):
    require(family in VALUE_FAMILIES and alpha>0 and len(items)==len(embeddings),'Invalid action-value fit')
    nonlinear=family.startswith('kernel_math_');encoder_family='semantic_math' if nonlinear else family
    states=[canonical_state(r['state']) for r in items];extra=np.array([rich_features(s) for s in states])
    encoder={'family':encoder_family,'numeric':fit_encoder(states,'counts'),'rich_fields':list(RICH_FIELDS),
        'rich_mean':extra.mean(axis=0).tolist(),'rich_scale':np.where(extra.std(axis=0)<1e-6,1.,extra.std(axis=0)).tolist(),
        'semantic_width':int(embeddings.shape[1])}
    x=np.array([vector(r['state'],e,encoder) for r,e in zip(items,embeddings)])
    reference=np.array([r['observed'][REFERENCE] if REFERENCE in r['observed'] else r['observed']['STOP'] for r in items])
    require(reference.shape==(len(items),3),'Need success/generated/submitted-token targets')
    bandwidth=float(family.rsplit('_',1)[1]) if nonlinear else None
    gram=kernel(x,x,bandwidth) if nonlinear else None
    heads={}
    for action in ACTION_IDS:
        if action==REFERENCE:continue
        ids=[i for i,r in enumerate(items) if action in r['observed']]
        require(ids,'Missing training labels for '+action)
        y=np.array([np.array(items[i]['observed'][action])-reference[i] for i in ids])
        heads[action]=fit_kernel_head(gram,y,ids,alpha) if nonlinear else ridge(x[ids],y,alpha,np.ones(len(ids)))
    model={'family':'joint_actions_v2','value_family':family,'regression':'kernel_ridge' if nonlinear else 'linear_ridge',
        'encoder':encoder,'reference_action':REFERENCE,
        'action_ids':list(ACTION_IDS),'answer_budget':4096,'ridge_alpha':float(alpha),
        'reference_head':fit_kernel_head(gram,reference,list(range(len(x))),alpha) if nonlinear else ridge(x,reference,alpha,np.ones(len(x))),
        'gain_heads':heads,
        'training_questions':[r['question_key'] for r in items]}
    if nonlinear:model.update(kernel_bandwidth=bandwidth,kernel_training_vectors=x.tolist())
    return model


def predict(model,state,embedding):
    x=vector(state,embedding,model['encoder']);nonlinear=model.get('regression')=='kernel_ridge'
    if nonlinear:
        if _KERNEL_CACHE[0] is not model:_KERNEL_CACHE[:]=[model,np.asarray(model['kernel_training_vectors'])]
        similarity=kernel(x[None,:],_KERNEL_CACHE[1],model['kernel_bandwidth'])[0]
        head=lambda h:kernel_head(h,similarity)
    else:head=lambda h:predict_head(h,x)
    base=head(model['reference_head']);out={}
    for name,(action,budget) in SPECS.items():
        p,g,i=base if name==REFERENCE else base+head(model['gain_heads'][name])
        out[name]={'probability':float(np.clip(p,0,1)),
            'action_tokens':float(np.clip(g*1024,1,4096+budget)),
            'submitted_tokens':float(np.clip(i*1024,1,32768)),
            'inference_calls':1 if action=='STOP' else 2,'tool_calls':int(action=='VERIFY')}
    return out


def resource_features(values,actions):
    g=np.array([v[a]['action_tokens'] for v,a in zip(values,actions)])/1024
    i=np.array([v[a]['submitted_tokens'] for v,a in zip(values,actions)])/1024
    return np.array([1.,g.mean(),g.max(),i.mean(),i.max(),
        np.mean([v[a]['inference_calls'] for v,a in zip(values,actions)]),
        np.mean([v[a]['tool_calls'] for v,a in zip(values,actions)])])


def fit_resources(batches,predictions_by_id,ridge_alpha=1.):
    xs=[];ys=[]
    for batch in batches:
        values=[predictions_by_id[q['state']['problem_id']] for q in batch['queries']]
        xs.append(resource_features(values,[q['decision']['action_id'] for q in batch['queries']]))
        ys.append([batch['action_wall_seconds'],np.mean([q['latency_seconds'] for q in batch['queries']])])
    x,y=np.array(xs),np.array(ys);require(len(x)>len(RESOURCE_FIELDS),'Too few actual resource contexts')
    penalty=np.sqrt(ridge_alpha)*np.eye(x.shape[1]);penalty[0,0]=0.
    return {name:nnls(np.r_[x,penalty],np.r_[y[:,j],np.zeros(x.shape[1])],maxiter=2000)[0].tolist()
        for j,name in enumerate(('action_wall_seconds','action_mean_latency_seconds'))}


def nondominated(values,allowed,reference,radii,quality_risk):
    features={}
    for action in allowed:
        v=values[action];radius=0. if action==reference else radii.get(action,0.)
        features[action]=np.array([-v['probability'],-v['probability']+quality_risk*radius,
            v['action_tokens'],v['submitted_tokens'],v['inference_calls'],v['tool_calls']])
    kept=[]
    for action in allowed:
        if action==reference:kept.append(action);continue
        dominated=False
        for other in allowed:
            if other==action:continue
            less=features[other]<=features[action]+1e-12
            strict=(features[other]<features[action]-1e-12).any()
            identical=np.max(abs(features[other]-features[action]))<=1e-12
            if less.all() and (strict or (identical and ACTION_IDS.index(other)<ACTION_IDS.index(action))):
                dominated=True;break
        if not dominated:kept.append(action)
    return kept


def plan_arrays(states,values,radii,quality_risk,prune=True,disabled=()):
    n=len(states);require(0<n<=8 and len(values)==n,'Joint action batches contain one to eight requests')
    allowed=[available(s) for s in states]
    require(all('STOP' in a for a in allowed),'Cannot finalize within the remaining allowance')
    allowed=[[a for a in row if a not in disabled] for row in allowed]
    require(all(row for row in allowed),'No eligible action')
    references=[REFERENCE if REFERENCE in a else 'STOP' for a in allowed]
    kept=[nondominated(v,a,r,radii,quality_risk) if prune else a for v,a,r in zip(values,allowed,references)]
    grid=np.indices(tuple(map(len,kept)),dtype=np.int8).reshape(n,-1).T
    indices=np.empty_like(grid)
    for j,row in enumerate(kept):indices[:,j]=np.array([ACTION_IDS.index(a) for a in row],np.int8)[grid[:,j]]
    fields={k:np.array([[v[a][k] for a in ACTION_IDS] for v in values])
        for k in ('probability','action_tokens','submitted_tokens','inference_calls','tool_calls')}
    selected={k:a[np.arange(n)[None,:],indices] for k,a in fields.items()}
    g=selected['action_tokens']/1024;i=selected['submitted_tokens']/1024
    x=np.array([np.ones(len(grid)),g.mean(axis=1),g.max(axis=1),i.mean(axis=1),i.max(axis=1),
        selected['inference_calls'].mean(axis=1),selected['tool_calls'].mean(axis=1)]).T
    probability=selected['probability'].mean(axis=1)
    radius=np.array([[0. if a==ref else radii.get(a,0.) for a in ACTION_IDS] for ref in references])
    uncertainty=radius[np.arange(n)[None,:],indices].mean(axis=1)
    return indices,probability,probability-quality_risk*uncertainty,x,references


def choose(model,states,embeddings,*,mode='guarded',cost_ratio=1.,latency_ratio=1.,quality_risk=.1,
           resource_risk=.25,min_quality_gain=0.,prefix_seconds=0.,feature_seconds=0.,
           controller_reserve_seconds=1.,prune=True,disabled=()):
    require(mode in ('guarded','utility','token_only','accuracy_only'),'Unknown policy')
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
    if mode=='guarded':
        feasible&=lower>=success[ref]+min_quality_gain-1e-12;eligible=np.flatnonzero(feasible);score=lower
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
        'constraint_scope':'Predictive constraints and empirical risk only; real overhead, accuracy, cost and latency require fresh measurement.'}
    return actions,values,resource,meta
