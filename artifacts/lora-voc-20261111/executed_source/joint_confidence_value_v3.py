"""Development action values augmented with frozen-head confidence features."""
from __future__ import annotations
import numpy as np
from scripts.audit_compare_study import require
from scripts.budget_gain import canonical_state
from scripts.frozen_head_confidence import FIELDS
from scripts.joint_actions_v2 import ACTION_IDS,REFERENCE,SPECS,VALUE_FAMILIES as OLD_FAMILIES
from scripts import joint_boosted_value_v3 as prior
from scripts.joint_value_v2 import rich_features,RICH_FIELDS,vector as base_vector
from voc_controller.gain_model import fit_encoder,ridge,predict_head

CONFIDENCE_FAMILIES=('linear_head_confidence','boosted_head_confidence_depth_2')
VALUE_FAMILIES=(*OLD_FAMILIES,*CONFIDENCE_FAMILIES)


def transformed_confidence(values):
    out=np.array(values,dtype=float,copy=True)
    out[...,4:7]=np.log(np.clip(out[...,4:7],1e-30,1.))
    return out


def vector(state,embedding,encoder):
    e=np.asarray(embedding,float);require(e.shape==(1032,) and np.isfinite(e).all(),'Need cached/fresh frozen state plus eight head features')
    base=base_vector(state,e[:1024],encoder)
    return np.r_[base,np.clip((transformed_confidence(e[1024:])-encoder['confidence_mean'])/encoder['confidence_scale'],-6,6)]


def fit_value(items,embeddings,family,alpha):
    if family not in CONFIDENCE_FAMILIES:return prior.fit_value(items,embeddings[:,:1024],family,alpha)
    require(embeddings.shape==(len(items),1032),'Frozen-head feature shape differs')
    states=[canonical_state(r['state']) for r in items];extra=np.array([rich_features(s) for s in states]);conf=transformed_confidence(embeddings[:,1024:])
    encoder={'family':'counts_math','numeric':fit_encoder(states,'counts'),'rich_fields':list(RICH_FIELDS),
        'rich_mean':extra.mean(axis=0).tolist(),'rich_scale':np.where(extra.std(axis=0)<1e-6,1.,extra.std(axis=0)).tolist(),
        'semantic_width':1024,'confidence_fields':list(FIELDS),'confidence_mean':conf.mean(axis=0),
        'confidence_scale':np.where(conf.std(axis=0)<1e-6,1.,conf.std(axis=0)),
        'confidence_transform':'Log probabilities at columns4/5/6 with1e-30 floor; training-only normalization.'}
    x=np.array([vector(r['state'],e,encoder) for r,e in zip(items,embeddings)])
    encoder['confidence_mean']=encoder['confidence_mean'].tolist();encoder['confidence_scale']=encoder['confidence_scale'].tolist()
    reference=np.array([r['observed'].get(REFERENCE,r['observed']['STOP']) for r in items]);nonlinear=family.startswith('boosted_')
    head=lambda xx,yy:prior.fit_head(xx,yy,2,alpha) if nonlinear else ridge(xx,yy,alpha,np.ones(len(xx)))
    gains={}
    for a in ACTION_IDS:
        if a==REFERENCE:continue
        ids=[i for i,r in enumerate(items) if a in r['observed']];require(ids,'Missing eligible confidence-state labels')
        gains[a]=head(x[ids],np.array([np.array(items[i]['observed'][a])-reference[i] for i in ids]))
    return {'family':'joint_actions_confidence_v3','regression':'boosted_head_confidence' if nonlinear else 'ridge_head_confidence',
        'value_family':family,'encoder':encoder,'reference_action':REFERENCE,'action_ids':list(ACTION_IDS),
        'answer_budget':4096,'ridge_alpha':float(alpha),'reference_head':head(x,reference),'gain_heads':gains,
        'requires_frozen_features':True,'requires_head_confidence':True,'head_projection_reserve_seconds':.05,
        'training_questions':[r['question_key'] for r in items],
        'feature_scope':'Untempered next-token frozen-head statistics; not gold answers or correctness certificates.'}


def predict(model,state,embedding):
    if model.get('regression')=='lora_action_values':
        from scripts.lora_value_math import predict as lora_predict
        return lora_predict(model,state,embedding)
    if model.get('regression') not in ('boosted_head_confidence','ridge_head_confidence'):
        return prior.predict(model,state,np.asarray(embedding)[:1024])
    x=vector(state,embedding,model['encoder']);head=prior.head_value if model['regression']=='boosted_head_confidence' else predict_head
    base=head(model['reference_head'],x);out={}
    for a,(action,budget) in SPECS.items():
        p,g,i=base if a==REFERENCE else base+head(model['gain_heads'][a],x)
        out[a]={'probability':float(np.clip(p,0,1)),'action_tokens':float(np.clip(g*1024,1,4096+budget)),
            'submitted_tokens':float(np.clip(i*1024,1,32768)),'inference_calls':1 if action=='STOP' else 2,'tool_calls':int(action=='VERIFY')}
    return out
