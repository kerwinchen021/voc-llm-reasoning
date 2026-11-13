"""Exact predicted utility for the selected three/four-action repair model."""
from itertools import product
import numpy as np
from scripts.audit_compare_study import require
from scripts.batch_tail_cost import predict as physical
from scripts.dense_stop_policy import corrected
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,available
from scripts.restart_risk_policy import inflate
from scripts.paired_repair_lora import ACTIONS,LONG_ACTIONS


def plan(values,states,cost,price,objective='tokens',prefix_seconds=0.,feature_seconds=0.,actions=ACTIONS):
    require(tuple(actions) in (ACTIONS,LONG_ACTIONS) and len(values)==len(states) and 0<len(states)<=8
        and objective in ('tokens','joint') and np.isfinite([price,prefix_seconds,feature_seconds]).all()
        and 0<=price<=1 and prefix_seconds>=0 and feature_seconds>=0,'Invalid repair utility')
    allowed=[[ACTION_IDS.index(a) for a in actions if a in available(s)] for s in states]
    require(all(row and 0 in row for row in allowed),'STOP must remain available')
    refs=[ACTION_IDS.index(REFERENCE) if ACTION_IDS.index(REFERENCE) in row else 0 for row in allowed]
    g=np.array([[v[a]['gain_over_stop'] for a in ACTION_IDS] for v in values]);t=np.array([[v[a]['action_tokens'] for a in ACTION_IDS] for v in values])
    require(np.isfinite(g).all() and np.isfinite(t).all() and (t>0).all() and (g[:,0]==0).all(),'Invalid repair forecasts')
    prefix=float(np.mean([len(s.reasoning) for s in states]));reference_tokens=prefix+t[np.arange(len(states)),refs].mean()
    overhead=prefix_seconds+feature_seconds+.1;ref=np.array([refs],np.int8)
    anchor=corrected(physical(cost['point'],values,ref)+prefix_seconds,ref,cost.get('plan_calibration'))[0]
    if objective=='tokens':
        chosen=np.array([min(row,key=lambda j:(-(g[i,j]-price*t[i,j]/max(reference_tokens,1.)),t[i,j],j)) for i,row in enumerate(allowed)],np.int8)
        count=int(np.prod([len(row) for row in allowed]));strategy='exact_separable'
    else:
        plans=np.array(list(product(*allowed)),np.int8);gain=g[np.arange(len(states))[None,:],plans].mean(1)
        tokens=prefix+t[np.arange(len(states))[None,:],plans].mean(1)
        mean=corrected(physical(cost['point'],values,plans)+overhead,plans,cost.get('plan_calibration'))
        upper=np.maximum(mean,corrected(physical(cost['point'],inflate(values,cost['token_tail']),plans)+overhead+cost['residual_margin_seconds'],plans,cost.get('plan_calibration')))
        risk=mean+.2*(upper-mean);normalized=((risk/np.maximum(anchor,.001)).sum(1)+tokens/max(reference_tokens,1.))/3
        utility=gain-price*normalized;i=int(np.lexsort((np.arange(len(plans)),tokens,normalized,-utility))[0]);chosen=plans[i]
        count=len(plans);strategy='exact_enumeration'
    predicted=corrected(physical(cost['point'],values,np.array([chosen]))+overhead,np.array([chosen]),cost.get('plan_calibration'))[0]
    metadata=dict(policy='paired_repair_stop_gain_v1',objective=objective,price=float(price),search_exact=True,search_strategy=strategy,
        candidate_plans=count,allowed_actions=list(actions),predicted_gain_over_stop=float(g[np.arange(len(states)),chosen].mean()),
        predicted_full_generated_tokens=float(prefix+t[np.arange(len(states)),chosen].mean()),reference_selected=bool(np.array_equal(chosen,refs)),
        fallback=False,hard_quality_floor_enforced=False,hard_caps_enforced=False,known_prefix_seconds=prefix_seconds,paid_feature_seconds=feature_seconds,
        scope='Exact optimum under predicted utility, not a realized quality/resource guarantee.')
    return [ACTION_IDS[i] for i in chosen],dict(batch_seconds=float(predicted[0]),mean_latency_seconds=float(predicted[1])),metadata
