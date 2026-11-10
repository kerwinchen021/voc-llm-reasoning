"""Paired action-value fitting and joint GPU-dollar/latency batch decisions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls

from scripts.audit_compare_study import digest,require
from scripts.budget_gain import BUDGETS,canonical_state
from voc_controller.gain_model import encode,fit_encoder,predict_head,ridge

FAMILIES=('counts','semantic')
ALPHAS=(1.,10.,100.)
COST_FIELDS=('intercept','mean_full_tokens_k','max_full_tokens_k','std_full_tokens_k',
             'continuation_fraction','distinct_budgets_fraction','max_budget_fraction','mean_prefix_tokens_k')


def vector(state,embedding,encoder):
    x=encode(canonical_state(state),encoder['numeric'])
    if encoder['family']=='semantic':
        e=np.asarray(embedding,dtype=float)
        require(e.shape==(encoder['semantic_width'],) and np.isfinite(e).all(),'Invalid causal feature vector')
        x=np.r_[x,3*e/max(float(np.linalg.norm(e)),1e-12)]
    return x


def fit(items,embeddings,family,alpha):
    encoder={'family':family,'numeric':fit_encoder([canonical_state(r['state']) for r in items],'counts'),
             'semantic_width':int(embeddings.shape[1]),'semantic_scale':3.}
    x=np.asarray([vector(r['state'],e,encoder) for r,e in zip(items,embeddings)])
    stop=np.asarray([r['observed'][0] for r in items])
    heads={}
    for b in BUDGETS[1:]:
        ids=[i for i,r in enumerate(items) if b in r['observed']]
        require(ids,'Missing paired budget labels')
        y=np.asarray([[items[i]['observed'][b][j]-stop[i,j] for j in (0,1)] for i in ids])
        heads[str(b)]=ridge(x[ids],y,alpha,np.ones(len(ids)))
    return {'family':'batch_value_v1','encoder':encoder,'heads':heads,
        'stop_head':ridge(x,stop,alpha,np.ones(len(items))),'ridge_alpha':alpha}


def predict(model,state,embedding):
    x=vector(state,embedding,model['encoder']);p0,c0=predict_head(model['stop_head'],x)
    output={0:{'probability':float(np.clip(p0,0,1)),'action_tokens':float(np.clip(c0*1024,1,4096))}}
    for b in BUDGETS[1:]:
        dp,dc=predict_head(model['heads'][str(b)],x)
        output[b]={'probability':float(np.clip(p0+dp,0,1)),
                   'action_tokens':float(np.clip((c0+dc)*1024,1,5632))}
    return output


def partitions(items,old_count,n):
    require(len(items)-old_count>=n,'Too few fresh question groups')
    order=sorted(range(old_count,len(items)),key=lambda i:hashlib.sha256(
        ('batch-value42:'+items[i]['question_key']).encode()).hexdigest())
    return [order[j::n] for j in range(n)]


def select(items,embeddings,old_count,n):
    folds=partitions(items,old_count,n);grid=[];candidates={}
    for family in FAMILIES:
        for alpha in ALPHAS:
            out={}
            for held in folds:
                hs=set(held);ids=[i for i in range(len(items)) if i not in hs]
                model=fit([items[i] for i in ids],embeddings[ids],family,alpha)
                for i in held:out[i]=predict(model,items[i]['state'],embeddings[i])
            errors=[float(np.mean([(out[i][b]['probability']-items[i]['observed'][b][0])**2
                for b in items[i]['observed']])) for i in sorted(out)]
            score=float(np.mean(errors));grid.append({'feature_family':family,'ridge_alpha':alpha,'question_mean_probability_mse':score})
            candidates[(family,alpha)]=out
    chosen=min(grid,key=lambda r:(r['question_mean_probability_mse'],-r['ridge_alpha'],r['feature_family']=='semantic'))
    return chosen,candidates[(chosen['feature_family'],chosen['ridge_alpha'])],grid


def cost_features(states,values,budgets):
    tokens=np.asarray([len(s.reasoning)+v[b]['action_tokens'] for s,v,b in zip(states,values,budgets)])/1024
    return np.array([1.,tokens.mean(),tokens.max(),tokens.std(),
        np.mean(np.asarray(budgets)>0),len(set(budgets))/4,max(budgets)/1536,
        np.mean([len(s.prompt+s.reasoning) for s in states])/1024])


def resource_prediction(model,states,values,budgets):
    x=cost_features(states,values,budgets)
    wall=max(.001,float(x@np.asarray(model['resource_heads']['batch_seconds'])))
    latency=max(.001,float(x@np.asarray(model['resource_heads']['mean_latency_seconds'])))
    return {'batch_seconds':wall,'mean_latency_seconds':latency,
        'gpu_usd_per_query':wall*model['gpu_usd_per_hour']/3600/len(states)}


def resource_targets(batch,feature_family):
    require(feature_family in FAMILIES,'Unknown serving feature family')
    # Both candidate families require feature acquisition during model selection,
    # but counts-only deployment performs no embedding forward. Remove that
    # shared acquisition work only from its counterfactual serving target.
    removed=batch['feature_stage']['wall_seconds'] if feature_family=='counts' else 0.
    values=np.array([batch['equivalent_full_batch_seconds'],batch['equivalent_full_mean_latency_seconds']])-removed
    require(np.isfinite(values).all() and (values>0).all(),'Invalid equivalent serving resource target')
    return values.tolist()


def choose_batch(model,states,embeddings,price,latency_price=0.,token_only=False):
    values=[predict(model,s.to_dict(),e) for s,e in zip(states,embeddings)]
    available=[list(BUDGETS) if s.finish_reason=='length' else [0] for s in states]
    if token_only:
        budgets=[max(a,key=lambda b:(round(v[b]['probability']-price*v[b]['action_tokens']/1024,12),-b))
                 for a,v in zip(available,values)]
    elif price==0 and latency_price==0:
        budgets=[max(a,key=lambda b:(round(v[b]['probability'],12),-b)) for a,v in zip(available,values)]
    else:
        def evaluate(bs):
            resources=resource_prediction(model,states,values,bs)
            accuracy=np.mean([v[b]['probability'] for v,b in zip(values,bs)])
            score=accuracy-price*resources['gpu_usd_per_query']/.001-latency_price*resources['mean_latency_seconds']/30
            return (round(float(score),12),-sum(bs),tuple(-b for b in bs))
        starts=[[min(cap,max(a)) for a in available] for cap in BUDGETS]
        starts.append([max(a,key=lambda b:(round(v[b]['probability']-.1*v[b]['action_tokens']/1024,12),-b)) for a,v in zip(available,values)])
        best=None
        for initial in starts:
            bs=list(initial)
            for _ in range(2):
                for i,a in enumerate(available):
                    bs=max((bs[:i]+[b]+bs[i+1:] for b in a),key=evaluate)
            if best is None or evaluate(bs)>evaluate(best):best=bs
        budgets=best
    return budgets,values,resource_prediction(model,states,values,budgets)


def train(package,old_snapshot,output,gpu_rate=.2129):
    package=Path(package);output=Path(output);output.mkdir(parents=True,exist_ok=False)
    old=json.loads(Path(old_snapshot).read_text())['items'];new=json.loads((package/'new-training-items.json').read_text())
    items=old+new
    for row in items:row['observed']={int(k):v for k,v in row['observed'].items()}
    embeddings=np.r_[np.load(package/'old-features.npy',allow_pickle=False),np.load(package/'new-features.npy',allow_pickle=False)]
    require(len(old)==320 and len(new)==64 and len(items)==len(embeddings)==384,'Training cohort changed')
    require(len({r['question_key'] for r in items})==384,'Duplicate training question')
    nested={};outer_reports=[]
    for held in partitions(items,320,4):
        hs=set(held);ids=[i for i in range(len(items)) if i not in hs]
        fitting=[items[i] for i in ids]
        chosen,_,_=select(fitting,embeddings[ids],320,3)
        model=fit(fitting,embeddings[ids],chosen['feature_family'],chosen['ridge_alpha'])
        for i in held:nested[i]=predict(model,items[i]['state'],embeddings[i])
        outer_reports.append({'held_question_keys':[items[i]['question_key'] for i in held],'selected':chosen})
        print(json.dumps({'nested_outer_complete':len(outer_reports)}),flush=True)
    chosen,oof,grid=select(items,embeddings,320,4)
    model=fit(items,embeddings,chosen['feature_family'],chosen['ridge_alpha'])
    from voc_controller.state import State
    by_id={r['state']['problem_id']:i for i,r in enumerate(items)};xs=[];ys=[]
    require(len(by_id)==len(items),'Duplicate training problem identities')
    for line in (package/'resource-batches.jsonl').read_text().splitlines():
        batch=json.loads(line);states=[State.from_dict(q['state']) for q in batch['queries']]
        ids=[by_id[s.problem_id] for s in states];values=[oof[i] for i in ids]
        budgets=[q['decision']['budget'] for q in batch['queries']]
        xs.append(cost_features(states,values,budgets));ys.append(resource_targets(batch,chosen['feature_family']))
    x=np.asarray(xs);y=np.asarray(ys)
    heads={};errors={}
    for j,key in enumerate(('batch_seconds','mean_latency_seconds')):
        coef,_=nnls(x,y[:,j],maxiter=1000);heads[key]=coef.tolist();errors[key]=float(np.mean((x@coef-y[:,j])**2))
    model.update(resource_heads=heads,resource_feature_names=list(COST_FIELDS),gpu_usd_per_hour=gpu_rate,
        training_questions=[r['question_key'] for r in items],training_question_count=384,
        training_source_sha256=digest(__file__),answer_budget=4096,budgets=list(BUDGETS),
        cost_supervision='Observed training batch action time plus shared prefix and the selected feature family work; counts-only targets exclude embedding forwards absent at deployment. Deployment calls are fresh end-to-end measurements.',
        cost_prediction_scope='OOF token predictions fit nonnegative batch-wall and mean-latency heads; approximate joint resource model, not guaranteed Q intervals.')
    import importlib.metadata
    manifest=json.loads((package/'manifest.json').read_text())
    model.update(solver_model=manifest['model'],sampling=manifest['run_config']['sampling'])
    report={'selected':chosen,'selection_grid':grid,'nested_outer_folds':outer_reports,
        'nested_probability_mse':float(np.mean([(nested[i][b]['probability']-items[i]['observed'][b][0])**2 for i in nested for b in items[i]['observed']])),
        'resource_training_mse_seconds_squared':errors,'resource_batch_examples':len(xs),
        'training_questions':384,'new_outer_validation_questions':64,'prior_B_C_E_test_labels_used_for_fitting':False,
        'fit_versions':{p:importlib.metadata.version(p) for p in ('numpy','scipy')},
        'scope':'Training-only model selection and nested prediction diagnostic; fresh held-out service confirmation required.',
        'input_sha256':{str(p):digest(p) for p in [Path(old_snapshot),package/'new-training-items.json',package/'old-features.npy',package/'new-features.npy',package/'resource-batches.jsonl']}}
    (output/'controller.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    (output/'TRAINING_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return model,report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('package','old-training','output'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--gpu-rate',required=True,type=float)
    args=parser.parse_args();require(np.isfinite(args.gpu_rate) and args.gpu_rate>0,'Verified positive rate required')
    model,report=train(args.package,args.old_training,args.output,args.gpu_rate)
    print(json.dumps({'training_complete':True,'feature_family':report['selected']['feature_family'],
                      'training_questions':report['training_questions']}))
