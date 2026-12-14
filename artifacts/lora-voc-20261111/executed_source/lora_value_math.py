"""CPU-reproducible value head and causal numeric inputs for a LoRA controller."""
from __future__ import annotations
import numpy as np
from scipy.special import expit
from scripts.audit_compare_study import require
from scripts.budget_gain import canonical_state
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,SPECS
from scripts.joint_value_v2 import rich_features
from voc_controller.state import features

REF=ACTION_IDS.index(REFERENCE)


def numeric(state):
    state=canonical_state(state.to_dict() if hasattr(state,'to_dict') else state)
    return np.r_[features(state),rich_features(state)]


def targets(items):
    y=np.zeros((len(items),6,3),np.float32);mask=np.zeros((len(items),6),bool)
    for i,row in enumerate(items):
        for a,value in row['observed'].items():
            j=ACTION_IDS.index(a);y[i,j]=value;mask[i,j]=True
    require(np.isfinite(y).all() and ((y[:,:,0]>=0)&(y[:,:,0]<=1)).all(),'Invalid neural training targets')
    return y,mask


def dense_head(head,hidden,numeric_values):
    h=np.asarray(hidden,float);n=np.asarray(numeric_values,float)
    normalized=(h-h.mean())/np.sqrt(h.var()+head['norm_eps'])
    normalized=normalized*np.array(head['norm_weight'])+head['norm_bias']
    x=np.r_[normalized,n];z=np.asarray(head['linear1_weight'])@x+head['linear1_bias']
    z=z*expit(z)
    return (np.asarray(head['linear2_weight'])@z+head['linear2_bias']).reshape(6,3)


def decode(raw):
    raw=np.asarray(raw,float);require(raw.shape==(6,3) and np.isfinite(raw).all(),'Invalid neural value logits')
    combined=raw+raw[REF];combined[REF]=raw[REF]
    p=expit(combined[:,0]);cost=np.logaddexp(0,combined[:,1:])
    out={}
    for i,(a,(action,budget)) in enumerate(SPECS.items()):
        out[a]={'probability':float(p[i]),'action_tokens':float(np.clip(cost[i,0]*1024,1,4096+budget)),
            'submitted_tokens':float(np.clip(cost[i,1]*1024,1,32768)),
            'inference_calls':1 if action=='STOP' else 2,'tool_calls':int(action=='VERIFY')}
    return out


def predict(model,state,embedding):
    n=np.clip((numeric(state)-model['numeric_mean'])/model['numeric_scale'],-6,6)
    return decode(dense_head(model['value_head'],embedding,n))
