"""CPU-only feature diagnostic on NEW FITTING questions, never test outcomes.

Compare probability summaries with frozen semantic vectors before deciding on a
later protocol amendment. OOF mean correctness/tokens here are training-side MC
replay; this script makes no measured serving dollar/time or confirmation claim.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
from scripts.audit_compare_study import digest,require
from scripts.advantage_design import ENCODER,TRAIN_ACTIONS
from scripts.advantage_head import inputs,prior_targets,budget_accuracy
from scripts.advantage_policy import plan
from scripts.joint_actions_v2 import ACTION_IDS,available,SPECS
from scripts.train_advantage_voc import prior_values
from voc_controller.state import State


def diagnostic(package,output):
    package=Path(package);items=json.loads((package/'new-training-items.json').read_text())
    hidden=np.load(package/'features.npy',allow_pickle=False);n=len(items)
    require(n>=128 and n%8==0 and hidden.shape==(n,1024),'Require a complete training-only snapshot of at least128 new questions')
    priors=prior_values(items,hidden);baseline=prior_targets(priors);states=[State.from_dict(r['state']) for r in items]
    x0=inputs(states,priors);h=(hidden-hidden.mean(1,keepdims=True))/np.maximum(hidden.std(1,keepdims=True),1e-6)
    truth=np.full_like(baseline,np.nan)
    for i,r in enumerate(items):
        for j,a in enumerate(ACTION_IDS):
            if a not in r['observed']:continue
            y=r['observed'][a];truth[i,j]=[y[0] if j==0 else y[0]-r['observed']['STOP'][0],np.log1p(y[1]),np.log1p(y[2])]
    cost=json.loads((ENCODER/'resource-model.json').read_text());rows=[];start=time.perf_counter()
    def observed(i,a):
        if a not in items[i]['observed']:
            require(a not in available(states[i]),'Missing observed eligible fitting action')
            a='STOP'
        y=items[i]['observed'][a]
        return y[0],len(states[i].reasoning)+1024*y[1]
    controls=[]
    for a in TRAIN_ACTIONS:
        actual=np.array([observed(i,a) for i in range(n)])
        controls.append(dict(name=a,mc_accuracy=float(actual[:,0].mean()),mc_full_generated_tokens=float(actual[:,1].mean())))
    for threshold in (.7,.8,.9):
        actual=np.array([observed(i,'STOP' if v['STOP']['probability']>=threshold else 'CONTINUE512') for i,v in enumerate(priors)])
        controls.append(dict(name='ConfidenceStop'+str(round(100*threshold)),mc_accuracy=float(actual[:,0].mean()),mc_full_generated_tokens=float(actual[:,1].mean())))
    ref=next(r for r in controls if r['name']=='CONTINUE512');kinds=[('summary',10.),('summary',100.),('pca16',10.),('pca16',100.),('pca32',10.),('pca32',100.),('full',100.),('full',1000.)]
    summaries=[]
    for name,alpha in kinds:
        estimates=baseline.copy()
        for fold in range(4):
            train=np.array([i for i in range(n) if (i//8)%4!=fold]);held=np.array([i for i in range(n) if (i//8)%4==fold]);x=x0.copy()
            if name!='summary':
                center=h[train].mean(0);z=h-center
                if name.startswith('pca'):
                    _,_,vt=np.linalg.svd(z[train],full_matrices=False);z=z@vt[:int(name[3:])].T
                x=np.c_[x,z]
            mean=x[train].mean(0);scale=x[train].std(0);scale[scale<1e-6]=1;x=np.clip((x-mean)/scale,-6,6)
            for j,a in enumerate(ACTION_IDS):
                if a not in TRAIN_ACTIONS:continue
                ids=train[np.isfinite(truth[train,j,0])];require(len(ids)>=24,'Too few fitting labels')
                residual=truth[ids,j]-baseline[ids,j];intercept=residual.mean(0);xx=x[ids];xc=xx-xx.mean(0)
                dual=np.linalg.solve(xc@xc.T+alpha*np.eye(len(ids)),residual-intercept)
                estimates[held,j]+=(x[held]-xx.mean(0))@xc.T@dual+intercept
        values=copy.deepcopy(priors)
        for i,v in enumerate(values):
            p0=float(np.clip(estimates[i,0,0],0,1))
            for j,a in enumerate(ACTION_IDS):
                gain=0. if j==0 else float(np.clip(estimates[i,j,0],-1,1))
                v[a].update(probability=float(np.clip(p0+gain,0,1)),gain_over_stop=gain,
                    prior_stop_probability=priors[i]['STOP']['probability'],
                    action_tokens=float(np.clip(np.expm1(np.clip(estimates[i,j,1],0,4))*1024,1,4096+SPECS[a][1])),
                    submitted_tokens=float(np.clip(np.expm1(np.clip(estimates[i,j,2],0,5))*1024,1,32768)))
        points=[]
        for price in (0.,.025,.05,.075,.1,.15,.2,.3,.4):
            aa=[]
            for block in range(n//8):
                sl=slice(8*block,8*(block+1));group=states[sl]
                actions,_,_=plan(values[sl],group,cost,price,prefix_seconds=max(s.prefix_wall_s for s in group),feature_seconds=.2)
                aa+=actions
            actual=np.array([observed(i,a) for i,a in enumerate(aa)])
            row=dict(kind=name,alpha=alpha,price=price,mc_accuracy=float(actual[:,0].mean()),mc_full_generated_tokens=float(actual[:,1].mean()),action_counts={a:aa.count(a) for a in TRAIN_ACTIONS})
            rows.append(row);points.append(row)
        scores=[budget_accuracy([r['mc_full_generated_tokens'] for r in points],[r['mc_accuracy'] for r in points],ref['mc_full_generated_tokens']*q) for q in (.6,.8,1.,1.2)]
        summary=dict(kind=name,alpha=alpha,token_frontier_score=float(np.mean([s if np.isfinite(s) else 0. for s in scores])))
        summaries.append(summary);print(json.dumps(summary),flush=True)
    result=dict(scope='Exploratory new FITTING-question OOF replay only; no official test outcomes; no measured deployment dollar or latency claim.',
        questions=n,old_encoder_fitting_questions=640,old_encoder_saw_these_new_questions=False,folds=4,models=summaries,controls=controls,operating_points=rows,
        source_sha256=digest(__file__),input_sha256={p.name:digest(p) for p in (package/'new-training-items.json',package/'features.npy')},wall_seconds=time.perf_counter()-start)
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    diagnostic(a.package,a.output)
