"""Exact restricted-action plans; no observed continuation outcome is an input."""
from itertools import product
import numpy as np
from scripts.audit_compare_study import require
from scripts.batch_tail_cost import predict as physical
from scripts.dense_stop_design import ACTIONS
from scripts.joint_actions_v2 import ACTION_IDS, REFERENCE, available
from scripts.restart_risk_policy import inflate


def mean_values(values, gains):
    result=[]
    for row in values:
        p=row['STOP']['probability'];copy={a:dict(v) for a,v in row.items()}
        for a in ACTION_IDS:
            g=0. if a=='STOP' else float(np.clip(gains.get(a,0.),-p,1-p))
            copy[a].update(gain_over_stop=g,probability=p+g)
        result.append(copy)
    return result


def corrected(resources, plans, calibration):
    """Training-only mixed-plan residual correction, if cross-validated."""
    if not calibration:return resources
    concentration=np.array([max(np.mean(row==a) for a in range(len(ACTION_IDS))) for row in plans])
    design=np.c_[np.ones(len(plans)),1-concentration]
    coef=np.asarray(calibration['coefficients'],float)
    require(coef.shape==(2,2) and np.isfinite(coef).all(),'Invalid on-policy residual calibration')
    result=np.maximum(.001,resources+design@coef)
    result[:,1]=np.minimum(result[:,1],result[:,0])
    return result


def plan(values, states, cost, price, objective='tokens', prefix_seconds=0., feature_seconds=0.):
    require(len(values)==len(states) and 0<len(states)<=8 and objective in ('tokens','joint')
        and np.isfinite([price,prefix_seconds,feature_seconds]).all() and 0<=price<=1
        and prefix_seconds>=0 and feature_seconds>=0, 'Invalid restricted plan')
    allowed=[[ACTION_IDS.index(a) for a in ACTIONS if a in available(s)] for s in states]
    require(all(row and 0 in row for row in allowed),'STOP must remain eligible')
    refs=[ACTION_IDS.index(REFERENCE) if ACTION_IDS.index(REFERENCE) in row else 0 for row in allowed]
    g=np.array([[v[a]['gain_over_stop'] for a in ACTION_IDS] for v in values])
    t=np.array([[v[a]['action_tokens'] for a in ACTION_IDS] for v in values])
    require(np.isfinite(g).all() and np.isfinite(t).all() and (g[:,0]==0).all() and (t>0).all(), 'Invalid causal forecasts')
    prefix=float(np.mean([len(s.reasoning) for s in states]));reference_tokens=prefix+t[np.arange(len(states)),refs].mean()
    overhead=prefix_seconds+feature_seconds+.1
    anchor=corrected(physical(cost['point'],values,np.array([refs],np.int8))+prefix_seconds,
        np.array([refs],np.int8),cost.get('plan_calibration'))[0]
    if objective=='tokens':
        # The additive token objective is exactly separable across requests.
        chosen=np.array([min(row,key=lambda j:(-(g[i,j]-price*t[i,j]/max(reference_tokens,1.)),t[i,j],j))
            for i,row in enumerate(allowed)],np.int8)
        count=int(np.prod([len(row) for row in allowed]));strategy='exact_separable'
    else:
        plans=np.array(list(product(*allowed)),np.int8)
        gain=g[np.arange(len(states))[None,:],plans].mean(1)
        tokens=prefix+t[np.arange(len(states))[None,:],plans].mean(1)
        mean=corrected(physical(cost['point'],values,plans)+overhead,plans,cost.get('plan_calibration'))
        tail=inflate(values,cost['token_tail'])
        upper=np.maximum(mean,corrected(physical(cost['point'],tail,plans)+overhead+cost['residual_margin_seconds'],plans,cost.get('plan_calibration')))
        risk=mean+.2*(upper-mean)
        normalized=((risk/np.maximum(anchor,.001)).sum(1)+tokens/max(reference_tokens,1.))/3
        utility=gain-price*normalized
        i=int(np.lexsort((np.arange(len(plans)),tokens,normalized,-utility))[0]);chosen=plans[i]
        count=len(plans);strategy='exact_enumeration'
    tokens=prefix+t[np.arange(len(states)),chosen].mean();gain=g[np.arange(len(states)),chosen].mean()
    resources=corrected(physical(cost['point'],values,np.array([chosen]))+overhead,
        np.array([chosen]),cost.get('plan_calibration'))[0]
    meta=dict(policy='restricted_stop_gain_v1',objective=objective,price=float(price),search_exact=True,
        search_strategy=strategy,candidate_plans=count,allowed_actions=list(ACTIONS),
        predicted_gain_over_stop=float(gain),predicted_full_generated_tokens=float(tokens),
        reference_selected=bool(np.array_equal(chosen,refs)),fallback=False,
        hard_quality_floor_enforced=False,hard_caps_enforced=False,
        known_prefix_seconds=prefix_seconds,paid_feature_seconds=feature_seconds,
        scope='Exact optimum only for the specified predicted utility and eligible restricted actions; no realized accuracy/resource guarantee.')
    return [ACTION_IDS[j] for j in chosen],dict(batch_seconds=float(resources[0]),mean_latency_seconds=float(resources[1])),meta
