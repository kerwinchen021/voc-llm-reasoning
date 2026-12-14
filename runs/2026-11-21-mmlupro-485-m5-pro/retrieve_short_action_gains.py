"""Transfer action gains using distinct neighbors from the measured development actions."""
from collections import Counter
from pathlib import Path
import json
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from audit_short_continuation_value import extension_prediction
from fit_phase2_repair_policy import partition
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import prepare
from train_short_pairwise_ranking import assemble,measure


def texts(root):
    corpus={}
    def add(q,d,seed):
        key=q["id"],seed
        assert d["id"]==key[0] and key not in corpus
        corpus[key]=(stem(q["question"]),d["draft"])
    for batches in prepare(root)[0].values():
        for batch in batches.values():
            for q,d,c in batch:add(q,d,c["seed"])
    folder=root/"additional-short-repair-development";audit=read(folder/"AUDIT.json")
    reg=checked_batch(folder/"REGISTRATION.json",audit["registration"])
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        roster=root/name/"cohort.jsonl";assert hash_file(roster)==reg["parents"][panel]["roster"]
        bank={q["id"]:q for q in map(json.loads,roster.read_text().splitlines())}
        for rel,h in audit["receipts"].items():
            group,filename=rel.split("/")
            if group!=panel:continue
            b=checked_batch(folder/rel,h);seed=int(Path(filename).stem.split("-")[-1])
            for q,d in zip(b["ids"],b["draws"],strict=True):add(bank[q],d,seed)
    return corpus


def similarities(train,test):
    def normalize(text):
        return re.sub(r"\d+(?:[.,]\d+)*"," NUM ",text.lower())
    similarity=0.
    for index in (0,1):
        vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,strip_accents="unicode",preprocessor=normalize)
        source=vectorizer.fit_transform([r["text"][index] for r in train])
        target=vectorizer.transform([r["text"][index] for r in test])
        similarity+=(target@source.T).toarray()/3
    scaler=StandardScaler().fit([r["x"] for r in train])
    x=scaler.transform([r["x"] for r in train]);z=scaler.transform([r["x"] for r in test])
    distance=np.mean((np.clip(x,-5,5)[None,:,:]-np.clip(z,-5,5)[:,None,:])**2,axis=2)
    return similarity+np.exp(-distance)/3


def forecasts(train,test):
    source_ids=[r["id"] for r in train]
    assert set(source_ids).isdisjoint(r["id"] for r in test)
    sim=similarities(train,test)
    extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
    pred=np.concatenate([predict(test,fit(train)),extension_prediction(extra,test)[:,None,:]],axis=1)
    eligible=np.stack([r["available"] for r in train])
    gains=np.stack([r["menu"][:,0]-r["menu"][0,0] for r in train])
    local={k:np.zeros_like(pred[:,:,0]) for k in (4,12)}
    neighbors=[]
    for i,row in enumerate(test):
        example={}
        for act in (1,2,3):
            chosen=[];seen=set()
            for j in np.argsort(-sim[i],kind="stable"):
                key=source_ids[j]
                if eligible[j,act] and key not in seen:
                    chosen.append(j);seen.add(key)
                    if len(chosen)==12:break
            assert chosen
            for k in local:
                j=chosen[:k]
                local[k][i,act-1]=np.average(gains[j,act],weights=np.maximum(sim[i,j],.01)**2)
            example[str(act)]=[source_ids[j] for j in chosen]
        neighbors.append(example)
    return pred,local,neighbors


def allocation(rows,pred,local,k,mix,price):
    gain=(1-mix)*pred[:,:,0]+mix*local[k]
    score=gain-price*np.maximum(0,pred[:,:,1])
    score=np.column_stack((np.zeros(len(rows)),score))
    score[~np.stack([r["available"] for r in rows])]=-np.inf
    return score.argmax(axis=1)


def train_choice(train):
    folds=partition(train,4,"retrieval-value-v1")
    checks=[]
    for i in range(4):
        source=[r for r,f in zip(train,folds) if f!=i]
        held=[r for r,f in zip(train,folds) if f==i and r["paired"]]
        if held:
            pred,local,_=forecasts(source,held);checks.append((held,pred,local))
    trials=[]
    for k,mix in ((4,0.),(4,.5),(12,.5),(4,1.),(12,1.)):
        for price in (.1,.5,2.):
            chosen=[];tested=[]
            for rows,pred,local in checks:
                tested+=rows;chosen.extend(allocation(rows,pred,local,k,mix,price))
            ss=measure(tested,chosen).values()
            rank=[-max(max(2*s["gen"]/s["control_gen"]-1,0.) for s in ss),
                  min((s["correct"]-s["control_correct"])/s["n"] for s in ss),
                  sum(s["correct"] for s in ss),-sum(s["total"] for s in ss)]
            trials.append(dict(k=k,mix=mix,price=price,rank=rank))
    return max(trials,key=lambda t:t["rank"]),trials


def run(root):
    corpus=texts(root);pools=assemble(root)
    for rows in pools.values():
        for r in rows:r["text"]=corpus.pop((r["id"],r["seed"]))
    assert not corpus
    results={}
    for target,held in pools.items():
        train=[r for k,rs in pools.items() if k!=target for r in rs]
        test=[r for r in held if r["paired"]]
        best,trials=train_choice(train)
        pred,local,neighbors=forecasts(train,test)
        setups=dict(selected=best,fixed_blend=dict(k=4,mix=.5,price=.5),regression=dict(k=4,mix=0.,price=.5),
                    same_price_regression=dict(k=4,mix=0.,price=best["price"]))
        scores={}
        for name,t in setups.items():
            a=allocation(test,pred,local,t["k"],t["mix"],t["price"])
            scores[name]=dict(stats=measure(test,a),choices={r["id"]+"/"+str(r["seed"]):int(i) for r,i in zip(test,a,strict=True)})
        results[target]=dict(best=best,trials=trials,results=scores,
                             training_neighbors={r["id"]+"/"+str(r["seed"]):n for r,n in zip(test,neighbors,strict=True)})
        print(target,best,[(k,s["correct"],s["gen"]) for k,s in scores["selected"]["stats"].items()])
    dest=root/"short-draft-continuation-development"
    atomic(dest/"RETRIEVED_ACTION_GAINS.json",dict(independent=False,runner=hash_file(Path(__file__)),parent=hash_file(dest/"ACTION_VALUE.json"),
           groups=results,scope="TF-IDF on question stem and already generated first draft, numerals replaced; vocabulary and IDF from fitting data only. Equal weight to question, draft and standardized scalar state similarity. Each neighbor must have an actual eligible action; both seed versions of a training question count at most once per query/action. Blend their observed paired accuracy gains with regression; leave cost forecast unchanged. Four-fold question-grouped selection within training only. Report 46 exposed development questions with four-branch receipts. Offline replay, no new model inference or end-to-end timing."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
