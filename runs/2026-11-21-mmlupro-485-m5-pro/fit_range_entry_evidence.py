"""Test whether two prompt-only letter probes improve four-action selection on held-out source folds."""
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from collect_sciq_word_reviews import register
from fit_range_actions import arc_menu, sources
from fit_science_entry_q import SEEDS, features
from fit_sciq_short_purchase import folds
from measure_native_resume import training_inputs
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import ROOT


def probe(draws):
    assert len(draws)==2 and all(sorted(d["order"])==[0,1,2,3] for d in draws)
    logits=np.array([np.array(d["logits"])[np.argsort(d["order"])] for d in draws])
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    avg=p.mean(axis=0)
    ordered=np.sort(p,axis=1)
    return np.r_[np.sort(avg),ordered[:,-1]-ordered[:,-2],
                 p[0].argmax()==p[1].argmax(),abs(p[0]-p[1]).sum()]


def evidence(root):
    src=root/ROOT/"sciq";word=src/"word-numbers";parent=root/ROOT/"range-training-mixed"
    joined={}
    def collect(rows):
        for r in rows:
            key=r.get("id",r["native"]["id"]),str(r.get("seed",r["native"]["seed"]))
            assert key not in joined
            joined[key]=r["entry"]
    for _,_,rows in training_inputs(src,word):
        collect(rows)
    mat=read(parent/"actions/MATRIX.json")
    for n,h in mat["receipts"].items():
        collect(checked_batch(parent/"actions"/n,h)["early"])
    f=root/"short-option-rotation-development"
    for n,h in read(f/"live-complete/AUDIT.json")["receipts"].items():
        if "ARC-Challenge" in n:
            collect(checked_batch(f/n,h)["rows"])
    return joined


def inputs(rows,draws):
    text=[];numeric=[];returns=[];bills=[]
    for r in rows:
        question,feat=features(r["question"])
        for j,s in enumerate(SEEDS):
            ds=draws[r["id"],s]
            text.append(question)
            numeric.append(np.r_[feat,probe(ds)])
            returns.append(r["outcomes"][j])
            gen=sum(d["generated"] for d in ds)
            bills.append([0,gen,gen+sum(d["submitted"] for d in ds)])
    return text,np.array(numeric),np.array(returns,dtype=float),np.array(bills)


def fit(train,test,draws):
    text,x,y,_=inputs(train,draws)
    test_text,xx,_,_=inputs(test,draws)
    vocab=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit(text[::2])
    scaler=StandardScaler().fit(x)
    x=np.column_stack([scaler.transform(x),vocab.transform(text).toarray()])
    xx=np.column_stack([scaler.transform(xx),vocab.transform(test_text).toarray()])
    target=y-y[:,0:1,:]
    target[:,:,1:]/=1024
    pred=[]
    for j in range(5):
        sample=np.random.default_rng(7001+j).choice(len(train),len(train),replace=True)
        weights=np.repeat(np.bincount(sample,minlength=len(train))*.5,2)
        head=Ridge(alpha=20.).fit(x,target.reshape(len(x),-1),sample_weight=weights)
        pred.append(head.predict(xx).reshape(len(xx),4,3))
    score=np.mean(pred,axis=0)
    return np.argmax(score[:,:,0]-.1*score[:,:,1],axis=1).reshape(len(test),2)


def summarize(rows,selection,draws):
    _,_,returns,bills=inputs(rows,draws)
    chosen=returns[np.arange(len(returns)),selection.ravel()]
    billed=(chosen+bills).reshape(len(rows),2,3)
    return dict(actual=billed.sum(axis=0).astype(int).tolist(),probe_extra=bills.reshape(len(rows),2,3).sum(axis=0).tolist(),
                action_counts=[np.bincount(selection[:,j],minlength=4).tolist() for j in range(2)],
                per_question={r["id"]:a.tolist() for r,a in zip(rows,selection,strict=True)})


def run(root):
    parent=root/ROOT/"range-training-mixed"
    reg=register(parent/"PAID_ENTRY_PROTOCOL.json",dict(runner=hash_file(Path(__file__)),
        training=hash_file(parent/"actions/MATRIX.json"),baseline_fit=hash_file(parent/"ABLATIONS.json"),
        scope="Two real no-rationale rotating-order letter probes taken before routing. Charge both probes in addition to all selected-arm costs, allowing independent re-execution without reuse. Identical head count, cost units and ridge penalty; each question contributes two half-weight observations in each bootstrap. Fixed single variant. Replay diagnostic only; no latency claim.",
        proceed="Prioritize whole-policy execution only if source question-fold accuracy improves on previous policy on both seeds, and exposed ARC-Challenge beats Original70 at half generated tokens on both seeds."))
    rows=sources(root);draws=evidence(root)
    cv=folds(rows,5);cross=np.zeros((len(rows),2),int)
    for j in range(5):
        idx=[i for i,r in enumerate(rows) if cv[r["id"]]==j]
        cross[idx]=fit([r for r in rows if cv[r["id"]]!=j],[rows[i] for i in idx],draws)
    source=summarize(rows,cross,draws)
    arc=arc_menu(root)
    transfer=summarize(arc,fit(rows,arc,draws),draws)
    ref=read(parent/"ABLATIONS.json");previous=ref["configs"]["both"]["source_cv"]["actual"]
    eligible=all(source["actual"][j][0]>previous[j][0] and transfer["actual"][j][0]>ref["baseline"][j][0]
                 and 2*transfer["actual"][j][1]<=ref["baseline"][j][1] for j in range(2))
    atomic(parent/"PAID_ENTRY_REPLAY.json",dict(registration=reg,source_cv=source,arc_replay=transfer,
           baseline=ref["baseline"],previous_cv=previous,eligible_for_live=eligible,independent=False))
    print(source["actual"],transfer["actual"],eligible)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
