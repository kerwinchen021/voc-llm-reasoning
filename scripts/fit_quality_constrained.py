"""Training-only direct policy selection for higher quality and lower full cost.

Inner folds choose by observed correctness subject to a cost ceiling and a
quality floor. Outer questions are never used to choose a candidate or price.
This reuses development data: it cannot certify an independent improvement.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_model import arrays, numeric
from scripts.signal_scale_design import BANK
from voc_controller.pipeline import read_jsonl, write_json


def design(x, features, mode):
    if mode=="numeric": return x
    blocks=features[:,[0],:] if mode=="last" else features[:,[1,2,3,4],:]
    return np.column_stack((x,blocks.reshape(len(x),-1)))


def fit_head(x,features,y,candidate):
    mode=candidate["representation"]
    if mode=="constant": return dict(candidate=candidate,mean=y.mean(0))
    z=design(x,features,mode)
    if candidate["estimator"]=="ridge":
        estimator=make_pipeline(StandardScaler(),Ridge(alpha=candidate["alpha"]*z.shape[1],solver="lsqr",tol=1e-7))
    else:
        estimator=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=candidate["min_leaf"],
            max_features=.33,random_state=20261117,n_jobs=1)
    estimator.fit(z,y)
    return dict(candidate=candidate,estimator=estimator)


def predict(head,x,features):
    raw=(np.tile(head["mean"],(len(x),1)) if "mean" in head else
         head["estimator"].predict(design(x,features,head["candidate"]["representation"])))
    gain=np.column_stack((np.zeros(len(x)),np.clip(raw[:,:2],-1,1)))
    cost=np.maximum(raw[:,2:]*1024,1)
    return gain,cost


def actions(gain,cost,terminal,price):
    a=np.argmax(gain-price*(cost-cost[:,:1])/1024,axis=1)
    a[terminal]=0
    return a


def values(correct,tokens,a):
    return np.column_stack((correct[np.arange(len(a)),:,a].mean(1),tokens[np.arange(len(a)),:,a].mean(1)))


def select(x,features,y,correct,tokens,terminal,protocol,seed,folds):
    split=list(KFold(folds,shuffle=True,random_state=seed).split(x))
    records=[];predictions={}; action_sets={}
    for i,c in enumerate(protocol["candidates"]):
        g,t=np.zeros((len(x),3)),np.zeros((len(x),3))
        for train,hold in split:
            require(not set(train)&set(hold),"Inner leakage")
            head=fit_head(x[train],features[train],y[train],c)
            g[hold],t[hold]=predict(head,x[hold],features[hold])
        predictions[i]=(g,t)
        for price in protocol["prices"]:
            a=actions(g,t,terminal,price);v=values(correct,tokens,a)
            key=f"head/{i}/price/{price:g}";action_sets[key]=a
            records.append(dict(key=key,candidate=i,price=price,accuracy=float(v[:,0].mean()),
                                full_tokens=float(v[:,1].mean()),kind="learned"))
    for k in range(3):
        a=np.full(len(x),k);a[terminal]=0;v=values(correct,tokens,a);key=f"fixed/{k}"
        action_sets[key]=a
        records.append(dict(key=key,action=k,accuracy=float(v[:,0].mean()),full_tokens=float(v[:,1].mean()),kind="fixed"))
    key=lambda r:(-r["accuracy"],r["full_tokens"],r["key"])
    fixed=min([r for r in records if r["kind"]=="fixed"],key=key)
    # A strong same-information control: select any head with no token penalty,
    # plus every fixed plan, by quality alone on the identical inner folds.
    quality=min([r for r in records if r["kind"]=="fixed" or r["price"]==0],key=key)
    ceiling=(1-protocol["required_token_saving"])*min(fixed["full_tokens"],quality["full_tokens"])
    floor=max(fixed["accuracy"],quality["accuracy"])
    eligible=[r for r in records if r["full_tokens"]<=ceiling and r["accuracy"]>=floor]
    selected=min(eligible,key=key) if eligible else quality
    return dict(selected=selected,quality=quality,fixed=fixed,feasible=bool(eligible),
                quality_floor=floor,token_ceiling=ceiling,candidates=records)


def deploy(recipe,xtrain,ftrain,ytrain,xhold,fhold,terminal,protocol):
    if recipe["kind"]=="fixed":
        a=np.full(len(xhold),recipe["action"]);a[terminal]=0
        return a,None
    head=fit_head(xtrain,ftrain,ytrain,protocol["candidates"][recipe["candidate"]])
    return actions(*predict(head,xhold,fhold),terminal,recipe["price"]),head


def run(source,features_dir,prior_audit,protocol_path,out):
    require(not out.exists(),"Preserve all earlier runs")
    start=time.perf_counter();p=json.loads(protocol_path.read_text());audit=json.loads(prior_audit.read_text())
    for name,sha in p["source_sha256"].items(): require(digest(name)==sha,"Changed source: "+name)
    require(audit["validation_used"] is False and audit["audit_passed_utc"],"Missing training audit")
    for name,sha in audit["training_source_sha256"].items(): require(digest(source/name)==sha,"Changed training data")
    require(digest(BANK/"train.jsonl")==p["training_bank_sha256"],"Changed training roster")
    require(digest(features_dir/"features.npy")==p["features_sha256"],"Changed feature array")
    rows=read_jsonl(source/"train.jsonl");bank=read_jsonl(BANK/"train.jsonl")
    manifest=json.loads((features_dir/"manifest.json").read_text())
    require(manifest["status"]=="complete" and manifest["validation_used"] is False,"Unsealed features")
    require([r["id"] for r in rows]==[r["id"] for r in bank]==manifest["ids"],"Different training order")
    require(len(rows)==512 and len(set(r["id"] for r in rows))==512,"Unexpected roster")
    features=np.load(features_dir/"features.npy",allow_pickle=False)
    require(features.shape==(512,5,1024) and np.isfinite(features).all(),"Bad features")
    audit_time=datetime.now(timezone.utc).isoformat()
    correct,tokens=arrays(rows,{r["id"]:r["answer"] for r in bank})
    y=np.column_stack((correct.mean(1)[:,1:]-correct.mean(1)[:,:1],tokens.mean(1)/1024))
    x=numeric(rows);terminal=np.array([r["prefix_finish"]!="length" for r in rows]);folds=[]
    selected_actions={k:np.full(len(rows),-1,dtype=int) for k in ("selected","quality","fixed")}
    for fold,(train,hold) in enumerate(KFold(p["outer_folds"],shuffle=True,random_state=p["seed"]).split(x)):
        require(not set(train)&set(hold),"Outer leakage")
        decision=select(x[train],features[train],y[train],correct[train],tokens[train],terminal[train],p,p["seed"]+fold+1,p["inner_folds"])
        for name in selected_actions:
            a,_=deploy(decision[name],x[train],features[train],y[train],x[hold],features[hold],terminal[hold],p)
            selected_actions[name][hold]=a
        folds.append(dict(fold=fold,train_ids=[rows[i]["id"] for i in train],hold_ids=[rows[i]["id"] for i in hold],**decision))
        print(json.dumps(dict(fold=fold,feasible=decision["feasible"],selected=decision["selected"]["key"])),flush=True)
    require(all((a>=0).all() for a in selected_actions.values()),"Missing outer decisions")
    v={k:values(correct,tokens,a) for k,a in selected_actions.items()}
    comparison={}
    boot=np.random.default_rng(p["seed"]).integers(0,len(rows),(2000,len(rows)))
    for name in ("quality","fixed"):
        delta=v["selected"]-v[name];samples=delta[boot].mean(1)*np.array([100,-1])
        comparison[name]=dict(accuracy_gain_pp=float(delta[:,0].mean()*100),
            token_saving=float(1-v["selected"][:,1].mean()/v[name][:,1].mean()),
            full_tokens_saved=float(-delta[:,1].mean()),ci95=np.quantile(samples,[.025,.975],axis=0).T.tolist())
    final=select(x,features,y,correct,tokens,terminal,p,p["seed"],p["outer_folds"])
    _,head=deploy(final["selected"],x,features,y,x,features,terminal,p)
    gate=all(r["accuracy_gain_pp"]>=p["required_accuracy_gain_pp"] and r["token_saving"]>=p["required_token_saving"] for r in comparison.values())
    out.mkdir(parents=True)
    joblib.dump(dict(head=head,recipe=final["selected"],protocol=p),out/"model.joblib",compress=3)
    report=dict(status="training_only_development",validation_used=False,fresh_validation_required=True,
        audit_passed_utc=audit_time,protocol_sha256=digest(protocol_path),training_source_sha256=audit["training_source_sha256"],
        features_sha256=p["features_sha256"],training_ids=[r["id"] for r in rows],
        means={k:dict(accuracy=float(a[:,0].mean()),full_tokens=float(a[:,1].mean())) for k,a in v.items()},
        comparisons=comparison,training_gate_passed=gate,outer_folds_feasible=sum(f["feasible"] for f in folds),
        folds=folds,final=final,choices={k:a.tolist() for k,a in selected_actions.items()},
        per_question={k:a.tolist() for k,a in v.items()},model_sha256=digest(out/"model.joblib"),
        total_s=time.perf_counter()-start,finished_utc=datetime.now(timezone.utc).isoformat(),
        versions={k:version(k) for k in ("numpy","scipy","scikit-learn","joblib")},interpretation=p["interpretation"])
    write_json(out/"DIAGNOSTIC.json",report)
    print(json.dumps({k:report[k] for k in ("means","comparisons","training_gate_passed","outer_folds_feasible","total_s")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","features-dir","prior-audit","protocol-path","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();run(a.source,a.features_dir,a.prior_audit,a.protocol_path,a.output)
