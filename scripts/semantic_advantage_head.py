"""Optional frozen-semantic contrast head for the pretest protocol amendment.

PCA is fitted only on the head's fitting questions. Its portable projection and
contrast coefficients need no additional encoder forward at deployment.
"""
import hashlib
import numpy as np
from scripts.audit_compare_study import require
from scripts.advantage_head import inputs, prior_targets, fit_tree, tree_predict
from scripts.joint_actions_v2 import ACTION_IDS,SPECS

_CACHE={}


def normalized(hidden):
    h=np.asarray(hidden,float)
    require(h.ndim==2 and len(h)>1 and h.shape[1]>1 and np.isfinite(h).all(),'Invalid frozen semantic matrix')
    return (h-h.mean(1,keepdims=True))/np.maximum(h.std(1,keepdims=True),1e-6)


def fit_projection(hidden,width=32):
    raw=np.asarray(hidden);key=(raw.shape,hashlib.sha256(raw.tobytes()).hexdigest(),width)
    if key in _CACHE:return _CACHE[key]
    h=normalized(raw);center=h.mean(0);_,_,basis=np.linalg.svd(h-center,full_matrices=False)
    basis=basis[:min(width,len(h)-1,h.shape[1])].copy()
    # Resolve arbitrary SVD column signs for cross-platform serialization.
    for row in basis:
        if row[np.argmax(abs(row))]<0:row*=-1
    result=dict(schema='fit_only_frozen_pca_v1',center=center.tolist(),basis=basis.tolist(),embedding_width=h.shape[1])
    if len(_CACHE)>=8:_CACHE.clear()
    _CACHE[key]=result
    return result


def project(model,hidden):
    h=np.asarray(hidden,float)
    require(h.ndim==2 and h.shape[1]==model['embedding_width'] and np.isfinite(h).all(),'Changed semantic geometry')
    h=(h-h.mean(1,keepdims=True))/np.maximum(h.std(1,keepdims=True),1e-6)
    if model['schema']=='row_normalized_full_v1':return h
    return (h-model['center'])@np.asarray(model['basis']).T


def weighted_ridge(design,target,weights,penalty):
    """Weighted ridge with exact dual solve when frozen features exceed rows."""
    if design.shape[1]<=len(design):
        return np.linalg.solve(design.T@(weights[:,None]*design)+np.diag(penalty),design.T@(weights[:,None]*target))
    scaled=design/np.sqrt(penalty);z=scaled*np.sqrt(weights[:,None])
    dual=np.linalg.solve(z@z.T+np.eye(len(z)),np.sqrt(weights[:,None])*target)
    return (z.T@dual)/np.sqrt(penalty[:,None])


def fit(items,values,kind,hidden,old_count=640):
    require(kind in ('semantic_ridge10','semantic_ridge100','semantic_boost40','full_ridge100','full_ridge1000') and len(items)==len(values)==len(hidden)
        and len(items)>old_count,'Invalid semantic contrast fit')
    projection=dict(schema='row_normalized_full_v1',embedding_width=np.asarray(hidden).shape[1]) if kind.startswith('full_') else fit_projection(hidden)
    x=np.c_[inputs([r['state'] for r in items],values),project(projection,hidden)]
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1;x=np.clip((x-mean)/scale,-6,6)
    baseline=prior_targets(values);weights=np.ones(len(items));weights[:old_count]=.25;heads={}
    for j,a in enumerate(ACTION_IDS):
        ids=np.array([i for i,r in enumerate(items) if a in r['observed']]);require(len(ids)>=24,'Too few observed semantic targets')
        truth=np.array([items[i]['observed'][a] for i in ids]);truth=truth.copy()
        if j:truth[:,0]-=np.array([items[i]['observed']['STOP'][0] for i in ids])
        truth[:,1:]=np.log1p(truth[:,1:]);residual=truth-baseline[ids,j];xx=x[ids];w=weights[ids]
        if 'ridge' in kind:
            design=np.c_[np.ones(len(xx)),xx];alpha=float(kind.rsplit('ridge',1)[1]);penalty=np.full(design.shape[1],alpha);penalty[0]=1.
            coef=weighted_ridge(design,residual,w,penalty)
            heads[a]=dict(coefficients=coef.tolist(),observed_labels=len(ids))
        else:
            bias=(w[:,None]*residual).sum(0)/(w.sum()+10.);current=np.tile(bias,(len(ids),1));trees=[]
            for _ in range(40):
                tree=fit_tree(xx,residual-current,w);current+=.05*tree_predict(tree,xx);trees.append(tree)
            heads[a]=dict(bias=bias.tolist(),learning_rate=.05,trees=trees,observed_labels=len(ids))
    return dict(schema='semantic_stop_relative_advantage_v1',kind=kind,projection=projection,
        mean=mean.tolist(),scale=scale.tolist(),heads=heads,old_question_weight=.25,
        target='STOP success; other action success minus STOP; log1p action generated/submitted tokens',
        semantic_fit_is_unsupervised_and_fit_question_only=True,extra_encoder_forwards=0)


def predict(model,states,values,hidden):
    require(model['schema']=='semantic_stop_relative_advantage_v1' and len(states)==len(values)==len(hidden),'Mismatched semantic deployment inputs')
    x=np.c_[inputs(states,values),project(model['projection'],hidden)];x=np.clip((x-model['mean'])/model['scale'],-6,6)
    p=prior_targets(values)
    for j,a in enumerate(ACTION_IDS):
        head=model['heads'][a]
        if 'coefficients' in head:p[:,j]+=np.c_[np.ones(len(x)),x]@np.asarray(head['coefficients'])
        else:
            p[:,j]+=head['bias']
            for tree in head['trees']:p[:,j]+=head['learning_rate']*tree_predict(tree,x)
    out=[]
    for i,row in enumerate(values):
        base=float(np.clip(p[i,0,0],0,1));r={}
        for j,a in enumerate(ACTION_IDS):
            gain=0. if j==0 else float(np.clip(p[i,j,0],-1,1))
            r[a]=dict(row[a],probability=float(np.clip(base+gain,0,1)),gain_over_stop=gain,
                prior_stop_probability=row['STOP']['probability'],
                action_tokens=float(np.clip(np.expm1(np.clip(p[i,j,1],0,4))*1024,1,4096+SPECS[a][1])),
                submitted_tokens=float(np.clip(np.expm1(np.clip(p[i,j,2],0,5))*1024,1,32768)))
        out.append(r)
    return out
