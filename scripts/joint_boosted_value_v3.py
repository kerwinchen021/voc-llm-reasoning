"""Small JSON-serializable tree ensembles for conditional computation gains.

Development only. The frozen v2 collection/evaluation never imports this module.
"""
from __future__ import annotations
import re
import numpy as np
from scripts.audit_compare_study import require
from scripts.budget_gain import canonical_state
from scripts.joint_actions_v2 import ACTION_IDS,SPECS,REFERENCE,fit_value as linear_fit,predict as old_predict
from scripts.joint_value_v2 import RICH_FIELDS,rich_features,vector as old_vector
from voc_controller.gain_model import fit_encoder,ridge,predict_head

FAMILIES=('linear_counts_progress','boosted_counts_depth_2','boosted_counts_depth_3')
EXTRA_FIELDS=('question_numbers','question_number_coverage','question_sentences','percent_markers',
    'rate_markers','difference_markers','last_line_has_number','last_line_complete_sentence',
    'reasoning_operation_markers','trailing_operator','unclosed_parenthesis','last_line_target_word_overlap')


def extra_features(state):
    q=state.question.lower();t=state.text.lower();last=t.splitlines()[-1] if t.splitlines() else ''
    number=lambda text:set(re.findall(r'\d+(?:\.\d+)?',text.replace(',','')))
    numbers=number(q);coverage=len(numbers&number(t))/max(1,len(numbers))
    target=q.split('?')[0].split('.')[-1];words=set(re.findall(r'[a-z]{3,}',target))
    last_words=set(re.findall(r'[a-z]{3,}',last))
    return np.array([np.log1p(len(numbers)),coverage,np.log1p(len(re.findall(r'[.!?]',q))),
        np.log1p(len(re.findall(r'%|\bpercent\b|\bfraction\b',q))),
        np.log1p(len(re.findall(r'\b(per|each|every|rate)\b',q))),
        np.log1p(len(re.findall(r'\b(left|remain|remaining|difference|less|more)\b',q))),
        float(bool(re.search(r'\d',last))),float(last.rstrip().endswith(('.',')','}'))),
        np.log1p(len(re.findall(r'[+*/=]|\b(total|subtract|multiply|divide)\b',t))),
        float(bool(re.search(r'[=+*/-]\s*$',t))),float(t.count('(')>t.count(')')),
        len(words&last_words)/max(1,len(words))],float)


def tree_values(tree,x):
    out=np.empty((len(x),len(tree['value'])),float)
    def visit(node,ids):
        if 'feature' not in node:out[ids]=node['value'];return
        mask=x[ids,node['feature']]<=node['threshold']
        visit(node['left'],ids[mask]);visit(node['right'],ids[~mask])
    visit(tree,np.arange(len(x)));return out


def fit_tree(x,y,depth,min_leaf,l2,rng,weights):
    value=y.sum(axis=0)/(len(y)+l2);node={'value':value.tolist()}
    if depth==0 or len(x)<2*min_leaf:return node
    best=None;parent=float(np.sum(weights*y.sum(axis=0)**2)/(len(y)+l2))
    features=rng.choice(x.shape[1],min(x.shape[1],max(8,int(np.sqrt(x.shape[1])))),replace=False)
    for feature in features:
        for threshold in np.unique(np.quantile(x[:,feature],[.2,.4,.6,.8])):
            left=x[:,feature]<=threshold;n=int(left.sum())
            if n<min_leaf or len(x)-n<min_leaf:continue
            ls=y[left].sum(axis=0);rs=y[~left].sum(axis=0)
            gain=float(np.sum(weights*(ls*ls/(n+l2)+rs*rs/(len(x)-n+l2)))-parent)
            if best is None or gain>best[0]+1e-12:best=(gain,int(feature),float(threshold),left)
    if best is None or best[0]<-1e-12:return node
    _,feature,threshold,left=best
    node.update(feature=feature,threshold=threshold,
        left=fit_tree(x[left],y[left],depth-1,min_leaf,l2,rng,weights),
        right=fit_tree(x[~left],y[~left],depth-1,min_leaf,l2,rng,weights))
    return node


def fit_head(x,y,depth,l2,*,rounds=32,min_leaf=12,rate=.15):
    require(len(x)==len(y) and len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all(),'Invalid tree fitting data')
    initial=y.mean(axis=0);pred=np.tile(initial,(len(y),1));rng=np.random.default_rng(20261111)
    weights=np.array([1.,.2,.2]) if y.shape[1]==3 else np.ones(y.shape[1]);trees=[]
    for _ in range(rounds):
        tree=fit_tree(x,y-pred,depth,min_leaf,l2,rng,weights);pred+=rate*tree_values(tree,x);trees.append(tree)
    return {'initial':initial.tolist(),'learning_rate':rate,'trees':trees}


def head_value(head,x):
    value=np.array(head['initial'],float)
    for tree in head['trees']:
        node=tree
        while 'feature' in node:node=node['left'] if x[node['feature']]<=node['threshold'] else node['right']
        value+=head['learning_rate']*np.array(node['value'])
    return value


def vector(state,embedding,encoder):
    base=old_vector(state,embedding,encoder);extra=extra_features(canonical_state(state))
    return np.r_[base,np.clip((extra-encoder['extra_mean'])/encoder['extra_scale'],-6,6)]


def fit_value(items,embeddings,family,alpha):
    if family not in FAMILIES:return linear_fit(items,embeddings,family,alpha)
    require(alpha>0 and len(items)==len(embeddings),'Invalid boosted action fit')
    states=[canonical_state(r['state']) for r in items];rich=np.array([rich_features(s) for s in states]);extra=np.array([extra_features(s) for s in states])
    encoder={'family':'counts_math','numeric':fit_encoder(states,'counts'),'rich_fields':list(RICH_FIELDS),
        'rich_mean':rich.mean(axis=0).tolist(),'rich_scale':np.where(rich.std(axis=0)<1e-6,1.,rich.std(axis=0)).tolist(),
        'semantic_width':1024,'extra_fields':list(EXTRA_FIELDS),'extra_mean':extra.mean(axis=0),
        'extra_scale':np.where(extra.std(axis=0)<1e-6,1.,extra.std(axis=0))}
    x=np.array([vector(r['state'],e,encoder) for r,e in zip(items,embeddings)])
    encoder['extra_mean']=encoder['extra_mean'].tolist();encoder['extra_scale']=encoder['extra_scale'].tolist()
    reference=np.array([r['observed'].get(REFERENCE,r['observed']['STOP']) for r in items])
    nonlinear=family!='linear_counts_progress';depth=int(family.rsplit('_',1)[1]) if nonlinear else 0;heads={}
    head=lambda xx,yy:fit_head(xx,yy,depth,alpha) if nonlinear else ridge(xx,yy,alpha,np.ones(len(xx)))
    for a in ACTION_IDS:
        if a==REFERENCE:continue
        ids=[i for i,r in enumerate(items) if a in r['observed']];require(ids,'Missing eligible tree labels')
        y=np.array([np.array(items[i]['observed'][a])-reference[i] for i in ids])
        heads[a]=head(x[ids],y)
    return {'family':'joint_actions_v3','regression':'boosted_trees' if nonlinear else 'ridge_progress','value_family':family,'encoder':encoder,
        'reference_action':REFERENCE,'action_ids':list(ACTION_IDS),'answer_budget':4096,'ridge_alpha':float(alpha),
        'tree_leaf_l2':float(alpha) if nonlinear else None,'tree_depth':depth,'reference_head':head(x,reference),'gain_heads':heads,
        'training_questions':[r['question_key'] for r in items],
        'feature_scope':'Causal count/math/question-number and completion features; no gold or future generations.'}


def predict(model,state,embedding):
    if model.get('regression') not in ('boosted_trees','ridge_progress'):return old_predict(model,state,embedding)
    x=vector(state,embedding,model['encoder']);head=head_value if model['regression']=='boosted_trees' else predict_head
    base=head(model['reference_head'],x);out={}
    for a,(action,budget) in SPECS.items():
        p,g,i=base if a==REFERENCE else base+head(model['gain_heads'][a],x)
        out[a]={'probability':float(np.clip(p,0,1)),'action_tokens':float(np.clip(g*1024,1,4096+budget)),
            'submitted_tokens':float(np.clip(i*1024,1,32768)),'inference_calls':1 if action=='STOP' else 2,'tool_calls':int(action=='VERIFY')}
    return out
