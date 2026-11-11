"""Quality-protected accuracy/GPU-dollar/latency control from causal states.

Predicted constraints and empirical risk penalties are not coverage guarantees.
Fallbacks keep all feature/controller work in the actual service ledger.
"""
from __future__ import annotations

import re
import numpy as np
from scipy.optimize import nnls

from scripts.audit_compare_study import require
from scripts.budget_gain import BUDGETS,canonical_state
from voc_controller.gain_model import encode, fit_encoder, predict_head, ridge
from voc_controller.state import State, verification

FAMILIES = ('counts_math', 'semantic_math')
RICH_FIELDS = ('has_arithmetic_check', 'arithmetic_valid', 'arithmetic_invalid',
    'unfinished_equation', 'revision_markers', 'boxed_numeric', 'answer_markers', 'last_line_chars')
RESOURCE_FIELDS = ('intercept', 'mean_action_tokens_k', 'max_action_tokens_k',
    'std_action_tokens_k', 'continuation_fraction', 'mean_prompt_tokens_k')


def rich_features(state):
    check = verification(state.text)
    return np.array([float(check is not None), float(check is not None and check['valid']),
        float(check is not None and not check['valid']), float(bool(re.search(r'=\s*$', state.text))),
        np.log1p(len(re.findall(r'\b(wait|mistake|instead|actually|reconsider|check)\b', state.text.lower()))),
        float(bool(re.search(r'\\boxed\s*\{[-+\d.,/%\s]+\}', state.text))),
        np.log1p(len(re.findall(r'\b(answer|therefore|thus|hence)\b', state.text.lower()))),
        np.log1p(len(state.text.splitlines()[-1]) if state.text.splitlines() else 0)], float)


def vector(state, embedding, encoder):
    s = canonical_state(state)
    extra = np.clip((rich_features(s)-np.asarray(encoder['rich_mean']))/np.asarray(encoder['rich_scale']), -6., 6.)
    x = np.r_[encode(s, encoder['numeric']), extra]
    if encoder['family'] == 'semantic_math':
        e = np.asarray(embedding, float)
        require(e.shape == (encoder['semantic_width'],) and np.isfinite(e).all(), 'Invalid causal embedding')
        x = np.r_[x, 3*e/max(float(np.linalg.norm(e)), 1e-12)]
    return x


def fit_value(items, embeddings, family, alpha):
    require(family in FAMILIES and alpha > 0 and len(items) == len(embeddings), 'Invalid value fit')
    states = [canonical_state(r['state']) for r in items]; extras = np.array([rich_features(s) for s in states])
    encoder = {'family': family, 'numeric': fit_encoder(states, 'counts'),
        'rich_fields': list(RICH_FIELDS), 'rich_mean': extras.mean(axis=0).tolist(),
        'rich_scale': np.where(extras.std(axis=0)<1e-6, 1., extras.std(axis=0)).tolist(),
        'semantic_width': int(embeddings.shape[1])}
    x = np.array([vector(r['state'], e, encoder) for r,e in zip(items,embeddings)])
    observed = [{int(k):v for k,v in r['observed'].items()} for r in items]
    reference = np.array([o[512] if 512 in o else o[0] for o in observed])
    heads = {}
    for budget in (0,128,1536):
        ids = [i for i,o in enumerate(observed) if budget in o]
        require(ids, 'Missing paired intervention labels')
        targets = np.array([np.asarray(observed[i][budget])-reference[i] for i in ids])
        heads[str(budget)] = ridge(x[ids], targets, alpha, np.ones(len(ids)))
    return {'family':'joint_value_v2','encoder':encoder,'reference_budget':512,'budgets':list(BUDGETS),
        'answer_budget':4096,'ridge_alpha':float(alpha),'reference_head':ridge(x,reference,alpha,np.ones(len(x))),
        'gain_heads':heads,'training_questions':[r['question_key'] for r in items]}


def predict(model, state, embedding):
    x = vector(state,embedding,model['encoder']); p,c = predict_head(model['reference_head'],x)
    out = {512:{'probability':float(np.clip(p,0,1)), 'action_tokens':float(np.clip(c*1024,1,5632))}}
    for budget in (0,128,1536):
        dp,dc = predict_head(model['gain_heads'][str(budget)],x)
        out[budget] = {'probability':float(np.clip(p+dp,0,1)),
            'action_tokens':float(np.clip((c+dc)*1024,1,4096 if budget==0 else 4096+budget))}
    return {b:out[b] for b in BUDGETS}


def resource_features(states, values, budgets):
    tokens = np.array([v[b]['action_tokens'] for v,b in zip(values,budgets)])/1024
    return np.array([1.,tokens.mean(),tokens.max(),tokens.std(),np.mean(np.array(budgets)>0),
        np.mean([len(s.prompt+s.reasoning) for s in states])/1024])


def fit_resources(batches, predictions_by_id, ridge_alpha=1.):
    xs=[];ys=[]
    for batch in batches:
        states=[State.from_dict(q['state']) for q in batch['queries']]
        values=[predictions_by_id[s.problem_id] for s in states]
        budgets=[q['decision']['budget'] for q in batch['queries']]
        xs.append(resource_features(states,values,budgets))
        # Actual remaining action work only. Shared work is measured separately.
        ys.append([batch['action_wall_seconds'],np.mean([q['latency_seconds'] for q in batch['queries']])])
    x,y=np.array(xs),np.array(ys); require(len(x)>len(RESOURCE_FIELDS),'Too few measured resource contexts')
    penalty=np.sqrt(ridge_alpha)*np.eye(x.shape[1]); penalty[0,0]=0.
    augmented=np.r_[x,penalty];zero=np.zeros(x.shape[1])
    return {name:nnls(augmented,np.r_[y[:,i],zero],maxiter=2000)[0].tolist()
        for i,name in enumerate(('action_wall_seconds','action_mean_latency_seconds'))}


def available(state):
    require(state.remaining>=4096,'Not enough allowance for the registered final answer')
    return [b for b in BUDGETS if b==0 or (state.finish_reason=='length' and state.remaining>=4096+b)]


def plans(states, values):
    n=len(states); require(0<n<=8 and len(values)==n,'Joint planner supports one to eight requests')
    indices=np.indices((4,)*n,dtype=np.int8).reshape(n,-1).T
    for i,state in enumerate(states):
        allowed=np.array([BUDGETS.index(b) for b in available(state)])
        indices=indices[np.isin(indices[:,i],allowed)]
    budgets=np.array(BUDGETS)[indices]
    tokens=np.array([[v[b]['action_tokens'] for b in BUDGETS] for v in values])
    probability=np.array([[v[b]['probability'] for b in BUDGETS] for v in values])
    selected_tokens=tokens[np.arange(n)[None,:],indices]/1024
    success=probability[np.arange(n)[None,:],indices].mean(axis=1)
    x=np.array([np.ones(len(indices)),selected_tokens.mean(axis=1),selected_tokens.max(axis=1),
        selected_tokens.std(axis=1),(budgets>0).mean(axis=1),
        np.full(len(indices),np.mean([len(s.prompt+s.reasoning) for s in states])/1024)]).T
    return budgets,success,x


def choose(model, states, embeddings, *, mode='guarded', cost_ratio=1., latency_ratio=1.,
           quality_risk=.1, resource_risk=0., min_quality_gain=0., prefix_seconds=0.,
           feature_seconds=0., controller_reserve_seconds=.05):
    require(mode in ('guarded','utility','token_only','accuracy_only'), 'Unknown joint policy')
    require(len(embeddings)==len(states),'Causal features and states must align')
    params=np.array([cost_ratio,latency_ratio,quality_risk,resource_risk,min_quality_gain,
        prefix_seconds,feature_seconds,controller_reserve_seconds],float)
    require(np.isfinite(params).all() and cost_ratio>0 and latency_ratio>0 and
        (params[2:]>=0).all(),'Invalid resource/quality parameters')
    values=[predict(model,s.to_dict(),e) for s,e in zip(states,embeddings)]
    bs,success,x=plans(states,values)
    wall=np.maximum(.001,x@np.array(model['resource_heads']['action_wall_seconds']))
    latency=np.minimum(wall,np.maximum(.001,x@np.array(model['resource_heads']['action_mean_latency_seconds'])))
    reference=[512 if 512 in available(s) else 0 for s in states]
    ref_index=int(np.flatnonzero((bs==reference).all(axis=1))[0])
    base_wall=prefix_seconds+wall[ref_index]; base_latency=prefix_seconds+latency[ref_index]
    overhead=prefix_seconds+feature_seconds+controller_reserve_seconds
    full_wall=overhead+wall;full_latency=overhead+latency
    rate=float(model['gpu_usd_per_hour']);require(np.isfinite(rate) and rate>0,'Need verified positive GPU rate')
    dollars=full_wall*rate/3600/len(states)
    radius=model.get('gain_error_radius',{})
    uncertainty=sum((bs==b)*float(radius.get(str(b),0.))*(np.array(reference)[None,:]!=b)
                    for b in BUDGETS).mean(axis=1)
    lower_success=success-quality_risk*uncertainty
    limits=np.array([base_wall*cost_ratio,base_latency*latency_ratio])
    margin=model.get('resource_difference_radius_seconds',{})
    feasible=(full_wall+resource_risk*margin.get('wall',0.)<=limits[0]+1e-10)&(
        full_latency+resource_risk*margin.get('latency',0.)<=limits[1]+1e-10)
    if mode=='guarded':
        feasible&=lower_success>=success[ref_index]+min_quality_gain-1e-12
        eligible=np.flatnonzero(feasible); score=lower_success
    elif mode=='utility':
        eligible=np.arange(len(bs));score=success-.1*dollars/.001-.05*full_latency/30
    elif mode=='token_only':
        eligible=np.arange(len(bs));score=success-.1*x[:,1]
    else:
        eligible=np.arange(len(bs));score=success
    fallback=len(eligible)==0
    if fallback:chosen=ref_index
    else:
        best=np.round(score[eligible],12);eligible=eligible[best==best.max()]
        resources=np.round(full_wall[eligible]/max(base_wall,.001)+full_latency[eligible]/max(base_latency,.001),12)
        eligible=eligible[resources==resources.min()]
        chosen=int(eligible[np.argmin(bs[eligible].sum(axis=1))])
    resource={'batch_seconds':float(full_wall[chosen]),'mean_latency_seconds':float(full_latency[chosen]),
        'gpu_usd_per_query':float(dollars[chosen])}
    meta={'mode':mode,'candidate_plans':len(bs),'fallback':fallback,
        'predicted_constraints_feasible':bool(feasible[chosen]),
        'fallback_may_exceed_requested_caps':bool(fallback and not feasible[chosen]),
        'reference_budgets':reference,'reference_predicted_accuracy':float(success[ref_index]),
        'predicted_accuracy':float(success[chosen]),'risk_adjusted_predicted_accuracy':float(lower_success[chosen]),
        'predicted_cost_cap_usd_per_query':float(limits[0]*rate/3600/len(states)),
        'predicted_mean_latency_cap_seconds':float(limits[1]),
        'known_prefix_seconds':prefix_seconds,'paid_feature_seconds':feature_seconds,
        'controller_reserve_seconds':controller_reserve_seconds,
        'constraint_scope':'Predictions with empirical risk penalties; not guaranteed actual budgets or universal noninferiority.'}
    return bs[chosen].tolist(),values,resource,meta
