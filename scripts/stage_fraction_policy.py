"""Same gain objective and candidate beam; change only physical stage forecasts."""
import numpy as np
from scripts.audit_compare_study import require
from scripts.batch_tail_allocator import candidate_plans
from scripts.restart_risk_policy import inflate
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,available
from scripts.advantage_design import TRAIN_ACTIONS
from scripts.stage_fraction_cost import physical

def plan(values,states,cost,price,prefix_seconds=0.,feature_seconds=0.,controller_reserve_seconds=.2):
 require(0<=price<=1 and len(values)==len(states) and 0<len(states)<=8,'Invalid phase-cost batch')
 allowed=[[ACTION_IDS.index(a) for a in available(s) if a in TRAIN_ACTIONS] for s in states]
 refs=[ACTION_IDS.index(REFERENCE) if REFERENCE in available(s) else 0 for s in states]
 confidence=[0 if v['STOP']['prior_stop_probability']>=.8 or r==0 else r for v,r in zip(values,refs)]
 gains=np.array([[v[a]['gain_over_stop'] for a in ACTION_IDS] for v in values]);require((gains[:,0]==0).all(),'STOP contrast changed')
 overhead=prefix_seconds+feature_seconds+controller_reserve_seconds
 anchor=physical(cost['point'],values,np.array([refs],np.int8))[0]+prefix_seconds
 tail=inflate(values,cost['token_tail']);tokens=np.array([[v[a]['action_tokens'] for a in ACTION_IDS] for v in values])
 prefix=np.mean([len(s.reasoning) for s in states]);anchor_tokens=prefix+tokens[np.arange(len(states)),refs].mean()
 def evaluate(ps):
  quality=gains[np.arange(len(states))[None,:],ps].mean(1);mean=physical(cost['point'],values,ps)+overhead
  upper=np.maximum(mean,physical(cost['point'],tail,ps)+overhead+cost['residual_margin_seconds'])
  return quality,quality,mean+.2*(upper-mean)
 ps,exact=candidate_plans(allowed,confidence,evaluate,anchor,256)
 matched=[[0 if v['STOP']['probability']>=t or r==0 else r for v,r in zip(values,refs)] for t in (.7,.8,.9)]
 ps=np.unique(np.r_[ps,np.asarray(matched,np.int8)],axis=0);quality,_,risk=evaluate(ps)
 full=prefix+tokens[np.arange(len(states))[None,:],ps].mean(1)
 normalized=((risk/np.maximum(anchor,.001)).sum(1)+full/max(anchor_tokens,1))/3
 i=int(np.lexsort((np.arange(len(ps)),normalized,-(quality-price*normalized)))[0]);chosen=ps[i]
 mean=physical(cost['point'],values,ps[[i]])[0]+overhead
 meta=dict(policy='stop_relative_learned_stage_cost_v1',price=price,search_exact=exact,candidate_plans=len(ps),
  predicted_gain_over_stop=float(quality[i]),predicted_full_generated_tokens=float(full[i]),reference_actions=[ACTION_IDS[j] for j in refs],
  reference_selected=bool(np.array_equal(chosen,refs)),reference_action_fraction=float(np.mean(chosen==refs)),
  fallback=False,hard_caps_enforced=False,hard_quality_floor_enforced=False,known_prefix_seconds=prefix_seconds,
  paid_feature_seconds=feature_seconds,controller_reserve_seconds=controller_reserve_seconds,
  scope='Frozen correctness and total-token predictions; learned continuation/finalization shares change only physical batch-cost estimates. No realized-resource guarantee.')
 return [ACTION_IDS[j] for j in chosen],dict(batch_seconds=float(mean[0]),mean_latency_seconds=float(mean[1])),meta
