"""Learn continuation shares from executed training traces; preserve total tokens."""
from __future__ import annotations
import numpy as np
from scipy.optimize import nnls
from scripts.advantage_head import inputs
from scripts.audit_compare_study import require
from scripts.batch_tail_cost import features as proxy_features, TAIL_FIELDS, TARGETS, reference_indices
from scripts.joint_actions_v2 import ACTION_IDS, SPECS
from scripts.reweighted_advantage_head import features as semantic_features
from scripts.semantic_advantage_head import weighted_ridge

FIELDS=tuple(s.replace('_proxy_', '_learned_stage_') for s in TAIL_FIELDS)

def design_inputs(states,values,hidden,kind):
 if kind=='constant':return np.zeros((len(states),0))
 if kind=='summary':return inputs(states,values)
 require(kind=='full','Invalid stage fraction features')
 return semantic_features(states,values,hidden)

def fit_fractions(items,values,hidden,targets,*,kind,alpha,old_ids):
 x=design_inputs([r['state'] for r in items],values,hidden,kind);mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1.
 x=np.clip((x-mean)/scale,-6,6);heads={}
 for action in ACTION_IDS:
  ids=[i for i,r in enumerate(items) if action in targets.get(r['state']['problem_id'],{})]
  if not ids:
   heads[action]=None;continue
  y=np.array([targets[items[i]['state']['problem_id']][action] for i in ids])[:,None]
  w=np.array([.25 if items[i]['state']['problem_id'] in old_ids else 1. for i in ids])
  xx=np.c_[np.ones(len(ids)),x[ids]];penalty=np.full(xx.shape[1],alpha);penalty[0]=1.
  heads[action]=dict(coefficients=weighted_ridge(xx,y,w,penalty)[:,0].tolist(),observed_questions=len(ids))
 return dict(schema='causal_stage_fraction_v1',kind=kind,alpha=alpha,mean=mean.tolist(),scale=scale.tolist(),heads=heads,
  scope='Share of generated action tokens spent in continuation, fitted only on observed uniform paired traces; STOP is structurally zero. Total generated-token and correctness forecasts remain frozen.')

def fractions(model,states,values,hidden):
 require(model['schema']=='causal_stage_fraction_v1','Wrong fraction model')
 x=design_inputs(states,values,hidden,model['kind']);x=np.clip((x-model['mean'])/model['scale'],-6,6);xx=np.c_[np.ones(len(x)),x];out=[]
 for i,row in enumerate(values):
  result={}
  for action in ACTION_IDS:
   head=model['heads'][action];g=row[action]['action_tokens'];budget=SPECS[action][1]
   share=0. if action=='STOP' else min(budget,max(0.,g-1))/g if head is None else float(np.clip(xx[i]@head['coefficients'],0,1))
   result[action]=dict(row[action],continuation_fraction=share)
  out.append(result)
 return out

def features(values,plans):
 x=proxy_features(values,plans,'tail');plans=np.asarray(plans)
 g=np.array([[v[a]['action_tokens'] for a in ACTION_IDS] for v in values])[np.arange(len(values))[None,:],plans]
 f=np.array([[v[a]['continuation_fraction'] for a in ACTION_IDS] for v in values])[np.arange(len(values))[None,:],plans]
 budgets=np.array([SPECS[a][1] for a in ACTION_IDS])[plans]
 cont=np.minimum(budgets,np.minimum(np.maximum(0.,g-1),g*f))/1024
 final=g/1024-cont
 x[:,10:14]=np.c_[cont.max(1),cont.mean(1),final.max(1),final.mean(1)]
 return x

def arrays(batches,predictions):
 x=[];y=[]
 for b in batches:
  vs=[predictions[q['state']['problem_id']] for q in b['queries']]
  ps=np.array([[ACTION_IDS.index(q['decision']['action_id']) for q in b['queries']]],np.int8)
  x.append(features(vs,ps)[0]);y.append([b['action_wall_seconds'],np.mean([q['latency_seconds'] for q in b['queries']])])
 return np.asarray(x),np.asarray(y)

def fit_cost(batches,predictions):
 x,y=arrays(batches,predictions);refs=reference_indices(batches);anchors=np.unique(refs)
 x,y=(np.r_[z-z[refs],.25*z[anchors]] for z in (x,y));penalty=np.eye(x.shape[1]);penalty[0,0]=0
 return dict(schema='stage_fraction_batch_cost_v1',feature_fields=list(FIELDS),paired_training=True,alpha=1.,
  heads={name:nnls(np.r_[x,penalty],np.r_[y[:,j],np.zeros(x.shape[1])],maxiter=10000)[0].tolist() for j,name in enumerate(TARGETS)})

def physical(model,values,plans):
 require(model['schema']=='stage_fraction_batch_cost_v1' and model['feature_fields']==list(FIELDS),'Wrong phase-cost model')
 result=np.maximum(.001,features(values,plans)@np.array([model['heads'][k] for k in TARGETS]).T)
 result[:,1]=np.minimum(result[:,1],result[:,0]);return result
