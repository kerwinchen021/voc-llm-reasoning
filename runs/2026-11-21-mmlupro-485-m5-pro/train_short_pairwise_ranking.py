"""Fit paired, cost-weighted action rankings with incomplete counterfactual observations."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from audit_short_continuation_value import extension_data,extension_prediction
from fit_eligible_repair_value import expanded
from fit_phase2_repair_policy import partition
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def assemble(root):
    pools=expanded(root);matched=extension_data(root,pools)
    keys={(r["id"],r["seed"]):r for rs in matched.values() for r in rs}
    full={}
    for group,rs in pools.items():
        out=[]
        for r in rs:
            ext=keys.get((r["id"],r["seed"]))
            menu=ext["menu"] if ext else np.vstack((r["v"],r["v"][0]))
            out.append(dict(r,menu=menu,paired=ext is not None,
                        available=np.array([True,r["allowed"],True,ext is not None and ext["can_extend"]])))
        full[group]=out
    return full


def heads(rows,price):
    keys=np.array([r["id"] for r in rows]);qids=np.unique(keys)
    x=np.stack([r["x"] for r in rows]);pairs=[]
    for i,r in enumerate(rows):
        utility=r["menu"][:,0]-price*r["menu"][:,1]/1024.
        options=list(combinations(np.flatnonzero(r["available"]),2))
        for a,b in options:
            diff=utility[b]-utility[a]
            if diff!=0:
                pairs.append((i,a,b,np.sign(diff),abs(diff)/len(options)))
    ri,a,b,sign,size=map(np.array,zip(*pairs,strict=True))
    ri=ri.astype(int);contrast=np.eye(4)[b.astype(int),1:]-np.eye(4)[a.astype(int),1:]
    models=[]
    for j in range(5):
        freq=Counter(np.random.default_rng(7327+j).choice(qids,len(qids),replace=True))
        w=np.array([freq[q]/2 for q in keys]);scaler=StandardScaler().fit(x,sample_weight=w)
        z=np.column_stack((np.ones(len(x)),scaler.transform(x)))
        design=(contrast[:,:,None]*z[ri,None,:]).reshape(len(ri),-1)
        signed=sign[:,None]*design;weights=w[ri]*size
        def loss(beta):
            margin=signed@beta
            objective=weights@np.logaddexp(0,-margin)+.5*(beta@beta)
            gradient=beta-signed.T@(weights*expit(-margin))
            return objective,gradient
        sol=minimize(loss,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":250,"gtol":1e-7})
        assert sol.success,sol.message
        models.append((scaler,sol.x.reshape(3,z.shape[1])))
    return models


def select(models,rows):
    x=np.stack([r["x"] for r in rows])
    utilities=np.mean([np.column_stack((np.ones(len(rows)),s.transform(x)))@coef.T for s,coef in models],axis=0)
    utilities=np.column_stack((np.zeros(len(rows)),utilities))
    utilities[~np.stack([r["available"] for r in rows])]=-np.inf
    return utilities.argmax(axis=1)


def measure(rows,actions):
    stats={}
    for r,act in zip(rows,actions,strict=True):
        assert r["available"][act]
        k=f'{r["panel"]}/{r["seed"]}';s=stats.setdefault(k,Counter())
        h,g,t=map(int,r["menu"][act]);ch,cg,ct=map(int,r["control"])
        s.update(n=1,correct=h,gen=g,total=t,control_correct=ch,control_gen=cg,control_total=ct)
        s[str(act)]+=1
    return stats


def tune(rows):
    fold=partition(rows,4,"short-pair-ranking-v1")
    trials=[]
    for price in (0.,.1,.25,.5,1.,2.):
        held=[];actions=[]
        for k in range(4):
            train=[r for r,f in zip(rows,fold,strict=True) if f!=k]
            test=[r for r,f in zip(rows,fold,strict=True) if f==k and r["paired"]]
            if test:
                held.extend(test);actions.extend(select(heads(train,price),test))
        scores=measure(held,actions)
        ss=scores.values()
        rank=[-max(max(0,2*s["gen"]/s["control_gen"]-1) for s in ss),
              min((s["correct"]-s["control_correct"])/s["n"] for s in ss),
              sum(s["correct"] for s in ss),-sum(s["total"] for s in ss)]
        trials.append(dict(price=price,rank=rank,stats=scores))
    return max(trials,key=lambda t:t["rank"])["price"],trials


def run(root):
    groups=assemble(root)
    folder=root/"short-draft-continuation-development"
    reference=read(folder/"ACTION_VALUE.json")
    result={}
    for target,panel in groups.items():
        train=[r for k,rs in groups.items() if k!=target for r in rs]
        test=[r for r in panel if r["paired"]]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        tuned,trials=tune(train)
        extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        prediction=np.concatenate([predict(test,fit(train)),extension_prediction(extra,test)[:,None,:]],axis=1)
        record=dict(tuned_price=tuned,trials=trials,results={})
        result[target]=record
        for price in sorted({.5,tuned}):
            u=prediction[:,:,0]-price*np.maximum(0,prediction[:,:,1])
            u=np.column_stack((np.zeros(len(test)),u))
            u[~np.stack([r["available"] for r in test])]=-np.inf
            baseline=u.argmax(axis=1)
            learned=select(heads(train,price),test)
            summary=measure(test,learned);control=measure(test,baseline)
            delta={}
            for k,s in summary.items():
                ix=[i for i,r in enumerate(test) if f'{r["panel"]}/{r["seed"]}'==k]
                changes=[int(test[i]["menu"][learned[i],0]-test[i]["menu"][baseline[i],0]) for i in ix]
                rng=np.random.default_rng(1397);boot=np.array(changes)[rng.integers(len(ix),size=(10000,len(ix)))].mean(axis=1)
                delta[k]=dict(switched=int(np.sum(learned[ix]!=baseline[ix])),fixes=changes.count(1),losses=changes.count(-1),
                              paired_delta_95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
                if price==.5:
                    ref=reference["measured_extension"][k]["rule"]
                    assert [control[k][j] for j in ("correct","gen","total")]==[ref["new_"+j] for j in ("correct","gen","total")]
            record["results"][str(price)]=dict(ranking=summary,regression=control,changes=delta,
                choices={f'{r["id"]}/{r["seed"]}':[int(a),int(b)] for r,a,b in zip(test,baseline,learned,strict=True)})
        print(target,tuned,[(k,s["correct"],s["gen"]) for k,s in record["results"][str(tuned)]["ranking"].items()])
    atomic(folder/"PAIRED_RANKING.json",dict(independent=False,runner=hash_file(Path(__file__)),
        source=hash_file(folder/"ACTION_VALUE.json"),groups=result,
        scope="Train on all measured action pairs in the other development groups with five question-level bootstrap heads. Pairwise logistic loss weights by realized absolute utility gap and equalizes pair count per state. Utility is correct minus price times generated/1024. Inference averages learned action scores and masks unavailable actions without charging cost twice. Fixed price 0.5 and price selected in training-only grouped folds are reported, with identical-price regression comparator. Results on matched four-action pilot groups only, with paid initial readout, all submitted input and sampled tokens. No live policy timing."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
