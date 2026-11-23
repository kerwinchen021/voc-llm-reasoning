"""Fit same-price within-form pairwise utility comparisons with absolute action anchors."""
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from collect_sciq_word_reviews import register
from fit_range_actions import sources
from fit_range_original_pairs import ROOT, folds, make, report, train_bank
from fit_science_entry_q import features
from fit_shared_prefix_purchase import collect
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels

PRICES=(.1,.5,2.)


def train(rows,price,pairwise):
    # Numeric prompt features only. Pair and anchor controls share every input, seed and cost.
    w=np.array([r["weight"] for r in rows]);x=np.stack([features(r["question"])[1] for r in rows])
    scale=StandardScaler().fit(x,sample_weight=w);x=np.clip(scale.transform(x),-4,4)
    x=np.column_stack([np.ones(len(x)),x])
    returns=np.array([r["outcomes"] for r in rows]);delta=returns[:,:,1]-returns[:,:,0]
    u=(delta[:,:,0]-price*delta[:,:,1]/1024).mean(axis=1)
    features_list=[];labels=[];weights=[];origins=[]
    def example(z,d,i,j,weight):
        if abs(d)<1e-8:return
        features_list.extend([z,-z]);labels.extend([d>0,d<0]);weights.extend([weight*abs(d)]*2);origins.extend([(i,j)]*2)
    for i in range(len(x)):
        example(x[i],u[i],i,i,1.)
        if pairwise:
            same=[j for j in range(i) if rows[i]["group"]==rows[j]["group"]]
            for j in same: example(x[i]-x[j],u[i]-u[j],i,j,1./max(1,len(same)))
    features_list=np.array(features_list);weights=np.array(weights);refs=np.array(origins);heads=[]
    for j in range(5):
        idx=np.random.default_rng(7001+j).choice(len(rows),len(rows),p=w/w.sum(),replace=True)
        count=np.bincount(idx,minlength=len(rows))
        # A draw of a training question carries all of its anchors; a pair needs both.
        freq=np.where(refs[:,0]==refs[:,1],count[refs[:,0]],count[refs[:,0]]*count[refs[:,1]])
        sample=weights*freq
        m=LogisticRegression(C=.5,fit_intercept=False,max_iter=300,solver="liblinear")
        m.fit(features_list,labels,sample_weight=sample);heads.append(m.coef_[0].tolist())
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads)


def choose(model,rows):
    x=np.array([features(r["question"])[1] for r in rows])
    x=np.clip((x-model["mean"])/model["scale"],-4,4)
    return (np.column_stack([np.ones(len(x)),x])@np.mean(model["heads"],axis=0)>0).astype(int)


def select(rows,pairs):
    cv=folds(rows,4);a=np.array([r["outcomes"] for r in rows]);w=np.array([r["weight"] for r in rows])
    original=np.einsum("q,qsc->sc",w,a[:,:,1]);grid=[]
    for price in PRICES:
        actions=np.zeros(len(rows),int)
        for j in range(4):
            ix=[i for i,r in enumerate(rows) if cv[r["id"]]==j]
            actions[ix]=choose(train([r for r in rows if cv[r["id"]]!=j],price,pairs),[rows[i] for i in ix])
        c=np.einsum("q,qsc->sc",w,a[np.arange(len(rows)),:,actions,:])
        excess=max(0.,max(2*c[:,1]/original[:,1]-1),max(c[:,2]/original[:,2]-1))
        diff=c[:,0]-original[:,0];grid.append(dict(price=price,rank=[-float(excess),float(min(diff)),float(sum(diff))],estimated=c.tolist()))
    selected=max(grid,key=lambda z:z["rank"])
    return dict(model=train(rows,selected["price"],pairs),selected=selected,grid=grid)


def source(root,out):
    a,b=train_bank(root);rows=[dict(r,weight=1.) for r in a+b];bank={r["id"]:r for r in sources(root)}
    for k,z in read(out/"AUDIT.json")["by_id"].items():
        rows.append(dict(make(k,bank[k]["question"],z["outcomes"]),weight=1/z["inclusion"]))
    for r in rows:
        f=bank[r["id"]]["form"];r["group"]="length" if f in ("metric","customary") else f
    fits={};scores={};decisions={}
    for name,pairs in [("anchors_only",False),("paired",True)]:
        tests=[];actions=[];prices={}
        for group in sorted({r["group"] for r in rows}):
            tr=[r for r in rows if r["group"]!=group];te=[r for r in rows if r["group"]==group]
            frozen=select(tr,pairs);use=choose(frozen["model"],te)
            prices[group]=frozen["selected"]["price"];tests.extend(te);actions.extend(use)
        fits[name]=select(rows,pairs);scores[name]=dict(report(tests,actions),prices=prices)
        decisions[name]={r["id"]:int(a) for r,a in zip(tests,actions,strict=True)}
    register(out/"PAIRED_RANK_FROZEN.json",dict(source=hash_file(out/"AUDIT.json"),runner=hash_file(Path(__file__)),
        fits=fits,held_source=scores,decisions=decisions,rule="Same utility price in constructing pair/anchor labels and interpreting the learned score at zero. Anchor control differs only by removal of within-form pair terms. Price selected on inner held-question training folds; outer complete forms kept separate."))
    print(scores)


def transfer(root,out):
    f=read(out/"PAIRED_RANK_FROZEN.json");word=root/ROOT/"sciq/word-numbers"
    questions={q["id"]:q["question"] for _,(_,qs,*_) in panels(root,word).items() for q in qs}
    vs=collect(root,"transfer");res={}
    for panel in sorted({r["panel"] for r in vs}):
        bank={}
        for r in vs:
            if r["panel"]==panel:bank.setdefault(r["id"],{})[str(r["seed"])]=dict(zip(("fixed16","original"),r["outcomes"].tolist()))
        rows=[make(k,questions[k],z) for k,z in bank.items()]
        panel_results={}
        for name,model in f["fits"].items():
            use=choose(model["model"],rows)
            panel_results[name]=dict(report(rows,use),bought_ids=[r["id"] for r,a in zip(rows,use,strict=True) if a])
        res[panel]=panel_results
    atomic(out/"PAIRED_RANK_TRANSFER.json",dict(independent=False,registration=hash_file(out/"PAIRED_RANK_FROZEN.json"),reports=res))
    print(res)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve();out=root/ROOT/"range-training-mixed/original-pairs/stratified"
    (source if sys.argv[2]=="source" else transfer)(root,out)
