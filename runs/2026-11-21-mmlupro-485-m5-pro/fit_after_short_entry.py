"""Fit a second-stage action on precisely billed short starts; retain the non-short paths."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_entry_path_portfolio import bound
from fit_passage_value_action import design
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from route_before_native_checkpoint import dataset


def prepare(root):
    src=root/"short-option-rotation-development/mmlu-transfer"
    short=read(src/"short-costs/AUDIT.json")["rows"]
    paths=read(src/"ENTRY_PATH_PORTFOLIO.json")["ledger"]
    scores={}
    for f,h in read(src/"retrieved/AUDIT.json")["receipts"].items():
        scores.update(checked_batch(src/"retrieved"/f,h)["records"])
    questions={r["id"]:r for name in PANELS for r in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
    groups=dataset(root);index={(r["id"],r["seed"]):r for g,rs in groups.items() if g!="ARC" for r in rs}
    active=defaultdict(list);fixed=defaultdict(list)
    for key,p in paths.items():
        seed=int(key.split("/")[-1]);batch_key=key.rsplit("/",1)[0];ids=p["ids"]
        rs=[index[k,seed] for k in ids];group=rs[0]["group"];assert all(r["group"]==group for r in rs)
        if key.split("/")[-2]!="blind_112":
            base=np.array([p["correct"],p["generated"],p["generated"]+p["submitted"]]);ref=np.sum([[r["original"],r["cg"],r["ct"]] for r in rs],axis=0)
            fixed[group].append(dict(key=batch_key,seed=seed,group=group,ids=ids,baseline=base,ref=ref))
            continue
        for k,r in zip(ids,rs,strict=True):
            s=short[f"{k}/{seed}"];v=s["short"];q=questions[k]["question"]
            features=design(q);j=s["choice"];sel=np.zeros(7) if features is None else features[j]
            x=np.r_[s["direct"],s["draft_generated"]/112,min(20.,s["margin"] or 0.)/10,
                    len(q)/1000,sum(c.isdigit() for c in q)/100,sel]
            ref=np.array([r["original"],r["cg"],r["ct"]])
            full=np.array(s["fallback"]) if s["direct"] else ref+np.array([0,v[1],v[2]])
            early=r["menu"][0]+np.array([0,v[1],v[2]])
            ds=scores[k]["draws"];pr=sum(np.array(d["logits"])[np.argsort(d["order"])] for d in ds)
            probe=[r["target"][pr.argmax()],v[1]+2,v[2]+2+sum(d["submitted"] for d in ds)]
            menu=np.stack([v,full,early,probe])
            baseline=int(s["direct"])
            assert menu[baseline].tolist()==s["fallback"]
            active[group].append(dict(key=k,seed=seed,group=group,ids=[k],x=x,menu=menu,baseline=baseline,ref=ref))
    return active,fixed


def forecast(train,test):
    x=np.stack([r["x"] for r in train]);z=np.stack([r["x"] for r in test])
    y=np.stack([r["menu"][:,:2]-r["menu"][r["baseline"],:2] for r in train]).astype(float);y[:,:,1]/=1024
    ids=np.unique([r["key"] for r in train]);heads=[]
    for n in range(5):
        ct=Counter(np.random.default_rng(7400+n).choice(ids,len(ids),replace=True))
        w=np.array([ct[r["key"]]/2 for r in train]);sc=StandardScaler().fit(x,sample_weight=w)
        reg=Ridge(alpha=12).fit(sc.transform(x),y.reshape(len(train),8),sample_weight=w)
        heads.append(reg.predict(sc.transform(z)).reshape(len(test),4,2))
    return np.mean(heads,axis=0)


def stats(rows,fixed,pred,price,margin):
    by=defaultdict(Counter);choices={}
    for r in fixed:
        h,g,t=map(int,r["baseline"]);ch,cg,ct=map(int,r["ref"])
        by[f'{r["group"]}/{r["seed"]}'].update(n=len(r["ids"]),correct=h,gen=g,total=t,base=h,base_gen=g,original=ch,original_gen=cg,original_total=ct)
    for r,ev in zip(rows,pred,strict=True):
        values=ev[:,0]-price*ev[:,1]-margin;values[r["baseline"]]=0.
        a=int(values.argmax());h,g,t=map(int,r["menu"][a]);ch,cg,ct=map(int,r["ref"])
        base,bg,_=map(int,r["menu"][r["baseline"]])
        by[f'{r["group"]}/{r["seed"]}'].update(n=1,correct=h,gen=g,total=t,base=base,base_gen=bg,original=ch,
            original_gen=cg,original_total=ct,changed=int(a!=r["baseline"]),fix=int(h>base),spoil=int(h<base))
        choices[f'{r["key"]}/{r["seed"]}']=a
    return dict(by_seed=by,choices=choices)


def attainable(rows,fixed):
    # Reuse grouped MILP, passing Original70 as the separate reference via a
    # translation of the correctness and cost axes against its expected column.
    # Directly formulate it here because Original70 after the short is a paid action.
    from scipy.optimize import milp,Bounds,LinearConstraint
    by=defaultdict(dict)
    for r in rows:by[r["key"]][r["seed"]]=r
    n=len(by);A=np.zeros((n+4,4*n+1));lo=np.ones(n+4);hi=np.ones(n+4)
    for j in range(n):A[j,4*j:4*j+4]=1
    offsets={};references={}
    for j,s in enumerate((103303,103307)):
        ms=[pair[s] for pair in by.values()]
        f=[r for r in fixed if r["seed"]==s];off=sum(r["baseline"] for r in f);ref=sum(r["ref"] for r in ms+f)
        offsets[s]=off;references[s]=ref
        A[n+2*j,:-1]=np.concatenate([r["menu"][:,0] for r in ms]);lo[n+2*j]=ref[0]+1-off[0];hi[n+2*j]=np.inf
        A[n+2*j+1,:-1]=np.concatenate([r["menu"][:,1] for r in ms]);A[n+2*j+1,-1]=-ref[1]/2
        lo[n+2*j+1]=-np.inf;hi[n+2*j+1]=-off[1]
    sol=milp(np.r_[np.zeros(4*n),1],integrality=np.r_[np.ones(4*n),0],bounds=Bounds(0,np.r_[np.ones(4*n),np.inf]),
        constraints=LinearConstraint(A,lo,hi),options={"mip_rel_gap":0})
    if sol.status==2:return dict(feasible_accuracy=False)
    assert sol.success,sol.message
    choices=sol.x[:-1].reshape(n,4).argmax(axis=1);result={}
    for s,offset in offsets.items():
        h,g,t=map(int,offset+sum(r[s]["menu"][a] for a,r in zip(choices,by.values())))
        ref=references[s];assert h>ref[0] and g<=ref[1]*sol.fun/2+1e-4
        result[s]=dict(correct=h,gen=g,total=t)
    return dict(feasible_accuracy=True,fraction_of_half_budget=sol.fun,stats=result,
                choices={k:int(a) for k,a in zip(by,choices)})


def run(root):
    active,fixed=prepare(root);a,b=active["fit_old"],active["fit_fresh"];train=a+b
    test=active["complement_old"]+active["complement_fresh"]
    cross=np.concatenate([forecast(b,a),forecast(a,b)]);trials={}
    f=fixed["fit_old"]+fixed["fit_fresh"]
    for price in (0.,.125,.25,.5,1.,2.):
        for m in (0.,.1,.25,.5,10.):
            trials[price,m]=stats(train,f,cross,price,m)["by_seed"]
    def rank(k):
        ss=trials[k].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),min(s["correct"]-s["original"] for s in ss),
                sum(s["correct"] for s in ss),-sum(s["gen"] for s in ss))
    best=max(trials,key=rank);pred=forecast(train,test)
    result=stats(test,fixed["complement_old"]+fixed["complement_fresh"],pred,*best)
    limits={g:attainable(active[g],fixed[g]) for g in ("complement_old","complement_fresh")}
    folder=root/"short-option-rotation-development/mmlu-transfer"
    atomic(folder/"AFTER_SHORT_ENTRY.json",dict(independent=False,runner=hash_file(Path(__file__)),
        short=hash_file(folder/"short-costs/AUDIT.json"),entry=hash_file(folder/"ENTRY_PORTFOLIO.json"),
        retrieval=hash_file(folder/"retrieved/AUDIT.json"),price=best[0],margin=best[1],result=result,
        validation={str(k):v for k,v in trials.items()},hindsight=limits,wall_seconds=None,
        scope="Keep other paths at their recorded baseline. After the actual 112-token short branch, retain the answer, buy Original70, buy native early answer with two entries, or buy two excerpt-letter reads. Charge all distinct requests. The usual short-to-Original70 trigger uses actual subset fallback results; alternative newly selected subsets use separately archived components, so policy outcomes require physical confirmation. Fit only the two original training halves. Hindsight assignment shared across seeds."))
    print(best,result["by_seed"],[(k,v.get("fraction_of_half_budget")) for k,v in limits.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
