"""Factor counterfactual gains into repairs and harms on paired training seeds.

Only actual paired STOP/action outcomes identify these conditional events;
aggregate action accuracies are never used to invent joint outcomes.
"""
import numpy as np
from scipy.special import expit,logit
from scripts.audit_compare_study import require
from scripts.advantage_head import inputs
from scripts.dense_stop_design import ACTIONS
from scripts.semantic_advantage_head import fit_projection,project
from voc_controller.state import State


def paired_counts(items,batches,repeats=4,actions=ACTIONS):
    require(type(repeats) is int and repeats>=2,'Conditional labels need paired repeats')
    outcomes={r['state']['problem_id']:{} for r in items}
    state_ids={r['state']['problem_id']:State.from_dict(r['state']).id for r in items if 'question' in r['state']}
    for b in batches:
        if b['kind']!='uniform':continue
        a=b['target_action_id']
        for q in b['queries']:
            pid=q['state']['problem_id']
            if pid in state_ids:require(State.from_dict(q['state']).id==state_ids[pid],'Paired conditional prefix differs')
            if a not in next(r['observed'] for r in items if r['state']['problem_id']==pid):continue
            key=a,b['repeat'];require(key not in outcomes[pid],'Duplicate paired event')
            require(type(q['correct']) is bool and q['decision']['action_id']==a,'Invalid paired event')
            outcomes[pid][key]=int(q['correct'])
    result=[]
    for r in items:
        labels=outcomes[r['state']['problem_id']];row={}
        for a in actions[1:]:
            if a not in r['observed']:continue
            require(all((b,k) in labels for b in ('STOP',a) for k in range(repeats)),'Missing paired conditional outcomes')
            stop=np.array([labels['STOP',k] for k in range(repeats)]);action=np.array([labels[a,k] for k in range(repeats)])
            row[a]=dict(repair_trials=int((1-stop).sum()),repair_successes=int(((1-stop)*action).sum()),
                harm_trials=int(stop.sum()),harm_successes=int((stop*(1-action)).sum()))
        result.append(row)
    return result


def logistic(x,success,trials,alpha):
    x=np.c_[np.ones(len(x)),x];y=np.asarray(success,float);w=np.asarray(trials,float)
    require(x.shape[0]==len(y)==len(w) and (w>=y).all() and (y>=0).all() and w.sum()>0,'Invalid conditional binomial counts')
    center=np.zeros(x.shape[1]);center[0]=logit((y.sum()+.5)/(w.sum()+1))
    penalty=np.full(x.shape[1],alpha);penalty[0]=1.;coef=center.copy()
    def loss(v):
        z=x@v;return float(np.sum(w*np.logaddexp(0,z)-y*z)+.5*np.sum(penalty*(v-center)**2))
    for _ in range(60):
        p=expit(x@coef);g=x.T@(w*p-y)+penalty*(coef-center)
        h=x.T@((w*p*(1-p))[:,None]*x)+np.diag(penalty)
        step=np.linalg.solve(h,g);rate=1.;old=loss(coef)
        while rate>1e-7 and loss(coef-rate*step)>old:rate*=.5
        coef-=rate*step
        if np.max(np.abs(rate*step))<1e-8:break
    require(np.isfinite(coef).all(),'Nonfinite conditional fit');return coef.tolist()


def fit(items,priors,hidden,counts,features='numeric',alpha=100.):
    require(len(items)==len(priors)==len(hidden)==len(counts) and features in ('pooled','numeric','semantic8'),'Changed paired repair inputs')
    states=[r['state'] for r in items];projection=fit_projection(hidden,8) if features=='semantic8' else None
    x=inputs(states,priors) if features!='pooled' else np.zeros((len(items),0))
    if projection is not None:x=np.c_[x,project(projection,hidden)]
    mean=x.mean(0);scale=x.std(0);scale[scale<1e-6]=1.;x=np.clip((x-mean)/scale,-6,6);heads={}
    for a in ACTIONS[1:]:
        ids=[i for i,c in enumerate(counts) if a in c];require(len(ids)>=16,'Too few actual paired prefixes')
        heads[a]={}
        for event in ('repair','harm'):
            heads[a][event]=logistic(x[ids],[counts[i][a][event+'_successes'] for i in ids],[counts[i][a][event+'_trials'] for i in ids],alpha)
    return dict(schema='paired_repair_harm_v1',features=features,projection=projection,mean=mean.tolist(),scale=scale.tolist(),
        heads=heads,alpha=alpha,questions=len(items),unobserved_joint_outcomes_imputed=False,
        formula='gain=(1-p_stop)*P(action_correct|stop_wrong)-p_stop*P(action_wrong|stop_correct)')


def predict(model,states,priors,hidden,registered,p0_source='registered'):
    require(model['schema']=='paired_repair_harm_v1' and p0_source in ('registered','frozen'),'Changed repair schema')
    x=inputs(states,priors) if model['features']!='pooled' else np.zeros((len(states),0))
    if model['projection'] is not None:x=np.c_[x,project(model['projection'],hidden)]
    x=np.c_[np.ones(len(x)),np.clip((x-model['mean'])/model['scale'],-6,6)];out=[]
    for i,(base,prior) in enumerate(zip(registered,priors)):
        p=(base if p0_source=='registered' else prior)['STOP']['probability'];row={a:dict(v) for a,v in base.items()}
        for a,v in row.items():
            g=0. if a=='STOP' else float(np.clip(v['gain_over_stop'],-p,1-p))
            v.update(probability=p+g,gain_over_stop=g)
        for a,h in model['heads'].items():
            r=float(expit(x[i]@h['repair']));harm=float(expit(x[i]@h['harm']));g=(1-p)*r-p*harm
            row[a].update(gain_over_stop=g,probability=p+g,conditional_repair_probability=r,conditional_harm_probability=harm)
        out.append(row)
    return out
