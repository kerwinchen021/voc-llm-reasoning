"""Train-only selection of causal lexical features; evaluate old validation once.

This is a one-checkpoint diagnostic, not a new independent test or a full
sequential-controller evaluation. The 512-question test member is never opened.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import time

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from scripts.paired_flip_stopping import base_features, design, observations, predict
from voc_controller.pipeline import read_jsonl

ROOT=Path("artifacts/paired-flip-stopping-20261113")
TRAIN=Path("outputs/paired-flip-cloud/training-archive/sequential")
BANK=Path("examples/cohorts/paired-flip-stopping-20261113")
CONFIG=Path("configs/prefix_signal_cpu_20261114.json")

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def subject(row, answer):
    """Features contain only the question and the observed 128-token prefix."""
    node=row["nodes"][0]
    if node["level"]!=128:
        raise ValueError("Unexpected first checkpoint")
    outcomes=observations(row,answer)
    later=next((i for i,n in enumerate(row["nodes"]) if n["level"]>=384),len(outcomes)-1)
    s,ts=outcomes[0]; c,tc=outcomes[later]
    return dict(id=row["id"],numeric=base_features(row["question"],len(row["prompt"]),node["reason_text"]),
        text="question: "+row["question"]+"\nprefix: "+node["reason_text"],label=2*s+c,
        stop=s,cont=c,stop_tokens=ts,cont_tokens=tc,eligible=node["reason_finish"]=="length")

def fit(data, c, text_weight):
    xx=np.asarray([d["numeric"] for d in data]); center=xx.mean(0);scale=np.maximum(.25,xx.std(0))
    num=csr_matrix(np.clip((xx-center)/scale,-4,4))
    vectorizer=None
    if text_weight:
        vectorizer=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=12000,sublinear_tf=True,
                                  token_pattern=r"(?u)\b\w+\b")
        num=hstack([num,vectorizer.fit_transform([d["text"] for d in data])*text_weight],format="csr")
    model=LogisticRegression(C=c,solver="lbfgs",max_iter=1000,tol=1e-7)
    model.fit(num,[d["label"] for d in data])
    return center,scale,vectorizer,model,text_weight

def infer(fitted,data):
    center,scale,vectorizer,model,text_weight=fitted
    num=csr_matrix(np.clip((np.asarray([d["numeric"] for d in data])-center)/scale,-4,4))
    if vectorizer is not None:
        num=hstack([num,vectorizer.transform([d["text"] for d in data])*text_weight],format="csr")
    p=np.zeros((len(data),4));p[:,model.classes_]=model.predict_proba(num)
    return p

def metrics(data,p):
    y=np.asarray([d["label"] for d in data]);net=(y==1).astype(float)-(y==2)
    return dict(n=len(data),net_mse=float(np.mean((p[:,1]-p[:,2]-net)**2)),
        rescue_auc=float(roc_auc_score(y==1,p[:,1])),spoil_auc=float(roc_auc_score(y==2,p[:,2])),
        rescue_brier=float(np.mean((p[:,1]-(y==1))**2)),spoil_brier=float(np.mean((p[:,2]-(y==2))**2)),
        predicted_rescue=float(p[:,1].mean()),observed_rescue=float(np.mean(y==1)),
        predicted_spoil=float(p[:,2].mean()),observed_spoil=float(np.mean(y==2)))

def choose_threshold(data,p):
    score=p[:,1]-p[:,2]
    thresholds=np.r_[score.min()-1,np.unique(score),score.max()+1]
    reference=np.mean([d["cont"] for d in data]); candidates=[]
    for t in thresholds:
        result=policy(data,score>t)
        if result["accuracy"]>=reference-1e-12:
            candidates.append((result["full_tokens"],-result["accuracy"],float(t),result))
    _,_,t,result=min(candidates)
    return t,result

def policy(data,do_continue):
    mask=np.asarray(do_continue,dtype=bool)&np.asarray([d["eligible"] for d in data])
    correct=np.asarray([d["cont"] if m else d["stop"] for d,m in zip(data,mask,strict=True)])
    tokens=np.asarray([d["cont_tokens"] if m else d["stop_tokens"] for d,m in zip(data,mask,strict=True)])
    return dict(n=len(data),correct=int(correct.sum()),accuracy=float(correct.mean()),
        full_tokens=float(tokens.mean()),continued=int(mask.sum()),stopped=int((~mask).sum()))

def export_head(fitted):
    center,scale,v,m,weight=fitted
    return dict(schema="prefix_lexical_signal_v1",checkpoint=128,cap=384,center=center.tolist(),scale=scale.tolist(),
        text_weight=weight,vocabulary=None if v is None else {k:int(x) for k,x in v.vocabulary_.items()},
        idf=None if v is None else v.idf_.tolist(),classes=m.classes_.tolist(),coef=m.coef_.tolist(),intercept=m.intercept_.tolist(),
        vectorizer=dict(ngram_range=[1,2],token_pattern=r"(?u)\b\w+\b",sublinear_tf=True,norm="l2",lowercase=True))

def run(output):
    cfg=read(CONFIG);output.mkdir(parents=True,exist_ok=False)
    reg=read(BANK/"manifest.json")
    official=Path("outputs/pinned-gsm8k/train.parquet")
    if digest(official)!=reg["official_train_sha256"]:raise ValueError("Official source changed")
    import pyarrow.parquet as pq
    source=pq.read_table(official).to_pylist()
    rows=read_jsonl(TRAIN/"fit.jsonl")+read_jsonl(TRAIN/"evaluation.jsonl")
    if len(rows)!=cfg["train_questions"] or len({r["id"] for r in rows})!=len(rows):raise ValueError("Changed training roster")
    if set(r["id"] for r in rows)!=set(read(ROOT/"heads.json")["training_ids"]):raise ValueError("Different training questions")
    train=[]
    for row in rows:
        gold=source[int(row["id"].split(":")[-1])]
        if row["question"]!=gold["question"]:raise ValueError("Question mismatch")
        train.append(subject(row,gold["answer"].rsplit("####",1)[1].strip()))
    train=[d for d in train if d["eligible"]]
    del source,rows
    folds=list(KFold(n_splits=cfg["folds"],shuffle=True,random_state=cfg["fold_seed"]).split(train))
    candidates=[];oofs={}
    started=time.monotonic()
    for weight in cfg["text_weights"]:
        for c in cfg["regularization_C"]:
            name=f"text{weight:g}_C{c:g}";p=np.zeros((len(train),4))
            for fit_i,predict_i in folds:
                f=fit([train[i] for i in fit_i],c,weight)
                p[predict_i]=infer(f,[train[i] for i in predict_i])
            row=dict(name=name,C=c,text_weight=weight,**metrics(train,p));candidates.append(row);oofs[name]=p
            print(json.dumps(dict(phase="train_cv",candidate=name,net_mse=row["net_mse"],rescue_auc=row["rescue_auc"])),flush=True)
    selected=min(candidates,key=lambda d:(d["net_mse"],d["name"]))
    numeric=min((r for r in candidates if r["text_weight"]==0),key=lambda d:(d["net_mse"],d["name"]))
    lexical=min((r for r in candidates if r["text_weight"]>0),key=lambda d:(d["net_mse"],d["name"]))
    named={"selected":selected,"numeric":numeric,"lexical":lexical}
    locked={};models={}
    for name,item in named.items():
        models[name]=fit(train,item["C"],item["text_weight"])
        t,result=choose_threshold(train,oofs[item["name"]])
        locked[name]=dict(candidate=item["name"],threshold=t,training_oof_policy=result,
                           model_file=name+"-head.json")
        (output/(name+"-head.json")).write_text(json.dumps(export_head(models[name])))
    lock=dict(protocol=cfg,training_ids=[d["id"] for d in train],selection=locked,candidates=candidates,
              created_before_validation_read=True,created_utc_epoch=time.time(),protocol_sha256=digest(CONFIG),
              heads_sha256={k:digest(output/v["model_file"]) for k,v in locked.items()})
    (output/"training-lock.json").write_text(json.dumps(lock,indent=2)+"\n")
    # Only after the train-only choice and its thresholds have been persisted.
    archive=ROOT/"flip/results.tar.gz"
    if digest(archive)!=read(ROOT/"flip/AUDIT.json")["archive_sha256"]:raise ValueError("Archive changed")
    member="outputs/token004-study/flip/validation.jsonl"
    with tarfile.open(archive) as tar:
        rows=[json.loads(line) for line in tar.extractfile(member)]
    validation_bank=read_jsonl(BANK/"validation.jsonl");gold={d["id"]:d["answer"] for d in validation_bank}
    if [r["id"] for r in rows]!=[r["id"] for r in validation_bank] or len(rows)!=cfg["validation_questions"]:
        raise ValueError("Changed validation roster")
    if {d["id"] for d in train}&set(gold):raise ValueError("Overlapping questions")
    val_all=[subject(row,gold[row["id"]]) for row in rows]
    eligible=np.asarray([d["eligible"] for d in val_all]);val=[d for d in val_all if d["eligible"]]
    predictions={k:infer(model,val_all) for k,model in models.items()}
    old=read(ROOT/"heads.json")
    predictions["previous_paired"]=predict(old["paired"],[design(d["numeric"],128,384) for d in val_all])
    prior=np.bincount([d["label"] for d in train],minlength=4)/len(train)
    predictions["constant_prior"]=np.tile(prior,(len(val_all),1))
    comparisons={k:metrics(val,p[eligible]) for k,p in predictions.items()}
    policies={k:policy(val_all,predictions[k][:,1]-predictions[k][:,2]>v["threshold"]) for k,v in locked.items()}
    policies.update(always_continue=policy(val_all,np.ones(len(val_all),bool)),always_stop=policy(val_all,np.zeros(len(val_all),bool)))
    columns=["id","label","stop","cont","stop_tokens","cont_tokens","eligible"]
    columns += [f"{k}_{suffix}" for k in predictions for suffix in ["rescue","spoil"]]
    with (output/"validation-predictions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator="\n");w.writeheader()
        for i,d in enumerate(val_all):
            row={k:d[k] for k in columns if k in d}
            for k,p in predictions.items():row.update({k+"_rescue":float(p[i,1]),k+"_spoil":float(p[i,2])})
            w.writerow(row)
    result=dict(scope=cfg["scope"],training_eligible=len(train),validation_eligible=len(val),
        selected=selected["name"],selection=locked,validation_prediction_metrics=comparisons,
        validation_policies=policies,train_only_selection=True,validation_already_used_by_prior_study=True,
        test_member_opened=False,read_archive_members=[member],gpu_hours=0,additional_paid_compute_usd=0,
        elapsed_seconds=time.monotonic()-started,training_lock_sha256=digest(output/"training-lock.json"),
        source_archive_sha256=digest(archive),config_sha256=digest(CONFIG))
    (output/"RESULTS.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);args=p.parse_args();run(args.output)
