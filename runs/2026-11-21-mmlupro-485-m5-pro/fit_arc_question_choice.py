"""Estimate seven pre-generation action values with question-grouped nested validation."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from mathbench_transfer_fit import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc

PRICES=(0.,.05,.1,.2,.4,.8,1.6,3.2,6.4)


def predict(x,values,train,test):
    # Predict the outcome and cost differences relative to the visible short answer.
    y=values[train].mean(axis=1)
    delta=y-y[:,4:5];delta[:,:,1:]/=1024.
    reg=make_pipeline(StandardScaler(),Ridge(alpha=30))
    reg.fit(x[train],delta.reshape(len(train),-1))
    return reg.predict(x[test]).reshape(len(test),y.shape[1],3)


def select(p,price):
    if price is None:return np.full(len(p),4,dtype=int)
    return (p[:,:,0]-price*p[:,:,1]).argmax(axis=1)


def evaluate(vals,group,pick):
    out=defaultdict(lambda:defaultdict(Counter))
    for v,label,a in zip(vals,group,pick,strict=True):
        for i,seed in enumerate(("103303","103307")):
            h,g,t=v[i,a];hc,gc,tc=v[i,2]
            out[label][seed].update(n=1,correct=int(h),gen=int(g),total=int(t),control_correct=int(hc),control_gen=int(gc),control_total=int(tc))
    return out


def run(root):
    folder=root/"arc-original-action-at-gate";path=folder/"MULTI_ACTION_BOUND.json";audit=read(path)
    questions=[];panels=[];values=[];matrices=[]
    data=root/"arc-author-train-numeric-development"
    for panel,source in read(data/"AUDIT.json")["panels"].items():
        f=data/source["file"];assert portable_voc.hash_file(f)==source["roster_sha256"]
        for q in map(json.loads,f.read_text().splitlines()):
            key=q["id"];questions.append(key);panels.append(panel)
            # Expose only display fields, never gold, to the shared feature extractor.
            matrices.append(features(dict(question=q["question"],category=q["category"])))
            values.append([audit["case_values"][panel][s][key] for s in ("103303","103307")])
    x=np.asarray(matrices);v=np.asarray(values,dtype=float);groups=np.asarray(panels);indices=np.arange(len(v))
    assert len(set(questions))==len(questions)==30
    # Assign cyclic folds within each source after hashing. Source membership controls folding only.
    folds=np.zeros(len(v),dtype=int)
    for group in set(groups):
        ordered=sorted(indices[groups==group],key=lambda i:sha256(questions[i].encode()).digest())
        for j,i in enumerate(ordered):folds[i]=j%5
    chosen=[];ledger={}
    for test in indices:
        train=indices[indices!=test];oof=np.zeros((len(train),v.shape[2],3))
        for fold in range(5):
            val=folds[train]==fold
            oof[val]=predict(x,v,train[~val],train[val])
        fits=[]
        for price in (None,*PRICES):
            m=evaluate(v[train],groups[train],select(oof,price))
            stats=[s for seeds in m.values() for s in seeds.values()]
            if all(2*s["gen"]<=s["control_gen"] for s in stats):
                rank=(min((s["correct"]-s["control_correct"])/s["n"] for s in stats),
                      sum(s["correct"] for s in stats),-sum(s["total"] for s in stats))
                fits.append((rank,price))
        price=max(fits,key=lambda t:t[0])[1]
        action=int(select(predict(x,v,train,[test]),price)[0]);chosen.append(action)
        ledger[questions[test]]=dict(price=price,action=audit["actions"][action])
    summary=evaluate(v,groups,chosen)
    atomic(folder/"QUESTION_ACTION_TRANSFER.json",dict(independent=False,by_panel=summary,selected=ledger,source_sha256=portable_voc.hash_file(path),
        runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Each outer fold excludes BOTH seeds of one question from training and price selection. Inside the remaining questions, five source-stratified question folds choose a cost multiplier or the fixed visible96 fallback under per-source, per-seed budgets. Deployable features see only question and category. Replays archived branch costs; end-to-end wall unmeasured."))
    print(summary,Counter(audit["actions"][a] for a in chosen))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
