"""Fit a source-held-out kernel policy for three paid actions using the first draft."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler

from fit_short_repair_value import data
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc


KINDS=("scalar","context","combined")
PRICES=(0.,.125,.25,.5,1.,2.,4.,8.)
STRENGTHS=(2.,20.)


def load(root):
    folder=root/"short-draft-hidden-value-development";audit=read(folder/"CAPTURE.json");states={}
    for panel,receipts in audit["receipts"].items():
        for name,sha in receipts.items():
            m=folder/panel/name;assert portable_voc.hash_file(m)==sha
            b=read(m);path=m.with_suffix(".npz");assert portable_voc.hash_file(path)==b["npz_sha256"]
            with np.load(path,allow_pickle=False) as z:vectors=z["vectors"]
            assert vectors.shape==(len(b["ids"]),4,1024)
            for i,vec in zip(b["ids"],vectors,strict=True):
                key=i,b["seed"];assert key not in states
                states[key]=(vec,b["width"],b["seconds"]/len(b["ids"]))
    panels=data(root);rows=[];groups=[]
    for panel,items in panels.items():
        for r in items:
            vec,charge,time=states.pop((r["id"],r["seed"]))
            rows.append(dict(r,h=vec,additional_inputs=charge,feature_seconds=time));groups.append(panel)
    assert not states and len(rows)==audit["states"]==188
    d={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    h=d["h"].astype(float)
    h/=np.maximum(np.linalg.norm(h,axis=2,keepdims=True),1.e-10)
    d["kernel"]=np.einsum("ial,jal->ij",h,h)/h.shape[1]
    return d,np.array(groups)


def centered(raw,train,test):
    gram=raw[np.ix_(train,train)];cross=raw[np.ix_(test,train)]
    grand=gram.mean();avg=gram.mean(axis=0)
    square=gram-avg[:,None]-avg[None,:]+grand
    scale=max(np.diag(square).mean(),1.e-10)
    return square/scale,(cross-avg[None,:]-cross.mean(axis=1,keepdims=True)+grand)/scale


def predict(d,train,test,kind,strength):
    kernels=[]
    if kind in ("scalar","combined"):
        sc=StandardScaler().fit(d["x"][train]);z=sc.transform(d["x"])
        kernels.append(centered(z@z.T,train,test))
    if kind in ("context","combined"):kernels.append(centered(d["kernel"],train,test))
    k,cross=[np.mean([pair[i] for pair in kernels],axis=0) for i in (0,1)]
    v=d["v"][train]
    y=(v[:,1:,:2]-v[:,:1,:2]).astype(float);y[:,:,1]/=1024.
    y=y.reshape(len(train),4);intercept=y.mean(axis=0)
    params=solve(k+strength*np.eye(len(k)),y-intercept,assume_a="pos")
    return (intercept+cross@params).reshape(len(test),2,2)


def assess(d,ix,pred,kind,price):
    gain=pred[:,:,0]-price*np.maximum(0,pred[:,:,1])
    gain[~d["allowed"][ix],0]=-np.inf
    choice=np.column_stack((np.zeros(len(ix)),gain)).argmax(axis=1)
    v=d["v"][ix,choice].copy()
    if kind!="scalar":v[:,2]+=d["additional_inputs"][ix]
    groups={};cases={}
    for j,k in enumerate(ix):
        group=d["panel"][k]+":"+str(d["seed"][k]);s=groups.setdefault(group,Counter())
        hit,gen,total=map(int,v[j]);ch,cg,ct=map(int,d["control"][k])
        s.update(n=1,correct=hit,generated=gen,total=total,control_correct=ch,control_generated=cg,control_total=ct,
                 first=int(choice[j]==0),repair=int(choice[j]==1),restart=int(choice[j]==2),
                 extra_inputs=int(d["additional_inputs"][k]) if kind!="scalar" else 0)
        cases[d["id"][k]+"/"+str(d["seed"][k])]=int(choice[j])
    return groups,cases


def run(root):
    d,g=load(root);ix=np.arange(len(g));report={}
    for target in ("old","fresh","ARC"):
        a,b=[ix[g==name] for name in ("old","fresh","ARC") if name!=target];test=ix[g==target]
        trials=[]
        for kind in KINDS:
            for strength in STRENGTHS:
                estimates=[predict(d,b,a,kind,strength),predict(d,a,b,kind,strength)]
                for price in PRICES:
                    held=[assess(d,i,p,kind,price)[0] for i,p in zip((a,b),estimates,strict=True)]
                    stats=[r for subset in held for r in subset.values()]
                    rank=[-max(max(0,2*r["generated"]/r["control_generated"]-1.) for r in stats),
                          min((r["correct"]-r["control_correct"])/r["n"] for r in stats),
                          sum(r["correct"] for r in stats),-sum(r["total"] for r in stats)]
                    trials.append(dict(kind=kind,strength=strength,price=price,rank=rank))
        alternatives={}
        for label,pool in (("selected",trials),("context_required",[t for t in trials if t["kind"]!="scalar"])):
            chosen=max(pool,key=lambda t:t["rank"]);train=np.r_[a,b]
            assert set(d["id"][train]).isdisjoint(d["id"][test])
            pred=predict(d,train,test,chosen["kind"],chosen["strength"])
            results,cases=assess(d,test,pred,chosen["kind"],chosen["price"])
            alternatives[label]=dict(calibration=chosen,by_panel=results,choices=cases)
        report[target]=alternatives
        s=alternatives["selected"];print(target,s["calibration"],[(p,v["correct"],v["generated"]) for p,v in s["by_panel"].items()])
    folder=root/"short-draft-hidden-value-development"
    atomic(folder/"AUDIT.json",dict(independent=False,source=portable_voc.hash_file(folder/"CAPTURE.json"),
         repair=portable_voc.hash_file(root/"first-short-repair-development/AUDIT.json"),runner=portable_voc.hash_file(Path(__file__)),
         by_target=report,scope="Two other development groups leave each other out to select kernel inputs, ridge penalty and marginal generated-token price. Refit with both groups and evaluate held group. Scalar path uses already-observed information. Any contextual path is charged the full additional padded prompt/first-draft forward pass; no generated tokens added by representation capture. Replayed policy totals, end-to-end wall time unmeasured."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
