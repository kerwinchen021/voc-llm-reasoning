"""Test early routing and its paired-seed attainable bound before spending the native prefix."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from combine_native_rotation_evidence import evidence
from compare_native_terminal_actions import gather
from fit_matched_native_rotation import bias_for
from learn_native_entry_disputes import learn,pair
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def dataset(root):
    groups=gather(root);f=root/"short-option-rotation-development";out=f/"mmlu-transfer"
    full={}
    for n,h in read(f/"stop-deferral/AUDIT.json")["receipts"].items():
        for r in checked_batch(f/"stop-deferral"/n,h)["rows"]:full[r["id"],r["seed"]]=r
    native={}
    for n,h in read(f/"MATCHED_NATIVE_TRANSFER.json")["receipts"].items():
        if n.startswith("source-"):
            for r in checked_batch(f/"matched-prefixes"/n,h)["rows"]:native[r["id"],r["seed"]]=r
    choices=read(f/"NATIVE_ENTRY_DISPUTES.json")["fusion_alternatives"]["native_override_on_fused"]
    complement=read(out/"AUDIT.json")["paired"]
    model=read(f/"live-smoke/MODEL.json")
    from run_native_entry_dispute_smoke import decide
    for group,rows in groups.items():
        if group.startswith("fit_"):
            other=groups["fit_fresh" if group=="fit_old" else "fit_old"];bias=bias_for(other)
        else:bias=np.array(model["position_bias"])
        for r in rows:
            k,s=r["id"],r["seed"];key=f"{k}/{s}";late=r["cheap"]
            if group.startswith("fit_"):
                n=native[k,s];i=choices[group[4:]]["choices"][key][0];g=n["gen"]+2
                early=[r["target"][i],g,g+n["sub"]+r["esub"]]
            elif group=="ARC":
                early=r["cheap"];n=full[k,s];i,_=decide(model,n,r["draws"]);g=n["gen"]+2
                late=[r["target"][i],g,g+n["sub"]+r["esub"]]
            else:
                info=complement[key];assert info[0]==group.split("_",1)[1] and info[4:]==[r["original"],r["cg"],r["ct"]]
                early=info[1:4]
            # Entry scores are bought for the routing decision on every question.
            original=[r["original"],r["cg"]+2,r["ct"]+2+r["esub"]]
            r["menu"]=np.array([early,late,original],int)
            prior=evidence(r["draws"][:2],bias);z=np.sort(prior);r["features"]=np.array([r["esub"]/256,
                z[-1]-z[-2],z[-1]-z[0],r["draws"][0]["choice"]==r["draws"][1]["choice"],
                sum(d["choice"]==prior.argmax() for d in r["draws"][:2])/2])
    return groups


def predicted(train,held):
    ids=np.unique([r["id"] for r in train]);keys=[r["id"] for r in train]
    x=np.stack([r["features"] for r in train]);z=np.stack([r["features"] for r in held])
    v=np.stack([r["menu"][:,:2] for r in train]);y=(v[:,1:]-v[:,:1]).astype(float);y[:,:,1]/=1024.
    preds=[]
    for j in range(5):
        ct=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True));w=np.array([ct[k]/2 for k in keys])
        sc=StandardScaler().fit(x,sample_weight=w)
        m=Ridge(alpha=20.).fit(sc.transform(x),y.reshape(len(y),4),sample_weight=w)
        preds.append(m.predict(sc.transform(z)).reshape(len(z),2,2))
    return np.mean(preds,axis=0)


def measure(rows,pred,p):
    changes=pred[:,:,0]-p*pred[:,:,1];actions=np.column_stack([np.zeros(len(rows)),changes]).argmax(axis=1)
    result=defaultdict(Counter);chosen={}
    for r,a in zip(rows,actions,strict=True):
        h,g,t=map(int,r["menu"][a])
        s=result[f'{r["group"]}/{r["seed"]}'];s.update(n=1,correct=h,gen=g,total=t,original=r["original"],
                original_gen=r["cg"],original_total=r["ct"],early=int(a==0),late=int(a==1),full_q=int(a==2))
        assert chosen.setdefault(r["id"],int(a))==a
    return dict(stats=result,choices=chosen)


def shared_bound(rows):
    by=defaultdict(dict)
    for r in rows:by[r["id"]][r["seed"]]=r
    keys=sorted(by);n=len(keys);nv=n*3+1
    matrix=[];lo=[];hi=[]
    for i in range(n):
        v=np.zeros(nv);v[3*i:3*i+3]=1;matrix.append(v);lo.append(1);hi.append(1)
    for seed in (103303,103307):
        rs=[by[k][seed] for k in keys]
        v=np.r_[np.concatenate([r["menu"][:,0] for r in rs]),0.]
        matrix.append(v);lo.append(1+sum(r["original"] for r in rs));hi.append(np.inf)
        v=np.r_[np.concatenate([r["menu"][:,1] for r in rs]),-sum(r["cg"] for r in rs)/2.]
        matrix.append(v);lo.append(-np.inf);hi.append(0.)
    model=milp(np.r_[np.zeros(nv-1),1],integrality=np.r_[np.ones(nv-1),0],
               bounds=Bounds(0.,np.r_[np.ones(nv-1),np.inf]),constraints=LinearConstraint(matrix,lo,hi),
               options={"mip_rel_gap":0.})
    if model.status==2:return dict(feasible_accuracy=False)
    assert model.success,model.message
    chosen=model.x[:-1].reshape(n,3).argmax(axis=1);stats={}
    for seed in (103303,103307):
        rs=[by[k][seed] for k in keys];h,g,t=map(int,np.sum([r["menu"][a] for r,a in zip(rs,chosen)],axis=0))
        ref=sum(r["original"] for r in rs);cg=sum(r["cg"] for r in rs)
        assert h>=ref+1 and 2*g<=cg*model.fun+1e-4
        stats[seed]=dict(correct=h,gen=g,total=t,original=ref,original_gen=cg)
    return dict(feasible_accuracy=True,min_worst_fraction_of_half_budget=model.fun,meets_half=model.fun<=1+1e-8,
                witness=dict(zip(keys,map(int,chosen))),stats=stats)


def run(root):
    groups=dataset(root);a=groups["fit_old"];b=groups["fit_fresh"];train=a+b
    test=[r for group,rows in groups.items() if not group.startswith("fit_") for r in rows]
    cross=np.concatenate([predicted(b,a),predicted(a,b)]);prices=(0.,.125,.25,.5,1.,2.,4.)
    scores={p:measure(train,cross,p)["stats"] for p in prices}
    def rank(stats):
        ss=stats.values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),min((s["correct"]-s["original"])/s["n"] for s in ss),
                sum(s["correct"] for s in ss),-sum(s["total"] for s in ss))
    best=max(prices,key=lambda p:rank(scores[p]))
    out=root/"short-option-rotation-development/mmlu-transfer"
    result=measure(test,predicted(train,test),best);bounds={g:shared_bound(rs) for g,rs in groups.items() if not g.startswith("fit_")}
    atomic(out/"ENTRY_PORTFOLIO.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(out/"TERMINAL_ACTIONS.json"),
           price=best,tuning=scores,result=result,shared_hindsight=bounds,wall_seconds=None,
           scope="At entry use the same two paid letter prompts to choose one complete policy per question across both seeds: frozen native early readout, full checkpoint numeric readout, or Original70. Even Original70 pays the two extra calls. MMLU early labels on the two complement groups were reconstructed on archived tokens. ARC full native scores measured on archived full checkpoints. Whole-group MMLU source tuning; targets are development. MILP gives the least worst-seed fraction of half the Original70 generation bill required by any label-dependent shared question assignment meeting the accuracy gate."))
    print(best,[(k,s["correct"],s["gen"]) for k,s in result["stats"].items()],[(k,v.get("min_worst_fraction_of_half_budget")) for k,v in bounds.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
