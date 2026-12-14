"""Train a common four-action entry Q and select its cost price using only training folds."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from buy_native_answer import ROOT, SEEDS
from collect_menu_training_returns import ACTIONS, REL
from collect_sciq_word_reviews import register
from fit_allocation_source_q import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

PRICES=(0.1,0.25,0.5,1.,2.,4.)
METRICS=["correct","generated","total"]


def prep(rows):
    x=np.stack([features(r["question"]) for r in rows])
    values=np.array([[[r["states"][str(seed)][a] for a in ACTIONS] for seed in SEEDS] for r in rows],float)
    return x,values


def fit(rows):
    x,vs=prep(rows)
    # Use differences on the same question and seed. The reference is the 64+160 natural answer.
    y=(vs-vs[:,:,1:2,:]).mean(axis=1)
    y[:,:,1:]/=1024
    groups=sorted({r["group"] for r in rows})
    w=np.zeros(len(rows))
    for group in groups:
        idx=[i for i,r in enumerate(rows) if r["group"]==group]
        local=np.array([rows[i]["weight"] for i in idx]);w[idx]=local/local.sum()/len(groups)
    scale=StandardScaler().fit(x,sample_weight=w)
    x=np.clip(scale.transform(x),-4,4)
    heads=[]
    for seed in range(5):
        ix=np.random.default_rng(19073+seed).choice(len(rows),len(rows),replace=True,p=w)
        m=Ridge(alpha=12).fit(x[ix],y[ix].reshape(len(ix),-1))
        heads.append(dict(coef=m.coef_.tolist(),intercept=m.intercept_.tolist()))
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads,
        action_cost_by_seed=np.einsum("i,isaj->saj",w,vs[:,:,:,1:]).tolist())


def predict(model,questions):
    z=np.clip((np.stack([features(q) for q in questions])-model["mean"])/model["scale"],-4,4)
    return np.mean([z@np.array(h["coef"]).T+h["intercept"] for h in model["heads"]],axis=0).reshape(-1,len(ACTIONS),3)


def choose(pred,price,questions):
    utility=pred[:,:,0]-price*pred[:,:,1]
    # The archived fixed16 readout assumes exactly four letter candidates, including in its learned position bias.
    for i,q in enumerate(questions):
        if len(options(q))!=4:utility[i,0]=-np.inf
    return np.argmax(utility,axis=1)


def summary(rows,choices,weighted=False):
    _,v=prep(rows)
    w=np.array([r["weight"] if weighted else 1. for r in rows])
    picked=v[np.arange(len(rows)),:,choices,:]
    return dict(n=len(rows),represented=float(sum(w)),counts=np.bincount(choices,minlength=len(ACTIONS)).tolist(),
        candidate=np.einsum("i,isj->sj",w,picked).tolist(),original=np.einsum("i,isj->sj",w,v[:,:,3]).tolist())


def select(rows):
    groups=sorted({r["group"] for r in rows})
    folds=np.zeros(len(rows),int)
    for group in groups:
        ix=sorted((i for i,r in enumerate(rows) if r["group"]==group),
                  key=lambda i:hashlib.sha256(("common-menu-fold/"+rows[i]["id"]).encode()).digest())
        folds[ix]=np.arange(len(ix))%5
    p=np.zeros((len(rows),len(ACTIONS),3))
    for f in range(5):
        test=np.where(folds==f)[0]
        p[test]=predict(fit([r for i,r in enumerate(rows) if folds[i]!=f]),[rows[i]["question"] for i in test])
    grid={}
    for price in PRICES:
        c=choose(p,price,[r["question"] for r in rows]);du=[];over=[]
        for g in groups:
            ix=[i for i,r in enumerate(rows) if r["group"]==g]
            # Raw observed returns and the design-weighted group must both respect the budgets.
            for weighted in (False,True):
                stats=summary([rows[i] for i in ix],c[ix],weighted)
                ca=np.array(stats["candidate"]);o=np.array(stats["original"])
                du.extend((100*(ca[:,0]-o[:,0])/stats["represented"]).tolist())
                over.extend(np.maximum(2*ca[:,1]/o[:,1]-1,ca[:,2]/o[:,2]-1).tolist())
        grid[str(price)]=dict(rank=[-max(0.,max(over)),min(du),float(np.mean(du))],choices=c.tolist())
    price=max(PRICES,key=lambda x:grid[str(x)]["rank"])
    return price,grid


def run(root):
    split=root/ROOT/REL;out=split/"common-menu";src=out/"TRAINING.json"
    raw=read(src)["rows"];inc=read(split.parent.parent/"AUDIT.json")["by_id"]
    rows=[dict(**v,id=k,weight=1/inc[k]["inclusion"] if k in inc else 1.) for k,v in sorted(raw.items())]
    assert len(rows)==95
    seal=register(out/"FIT_REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=hash_file(src),seeds=list(SEEDS),
        prices=list(PRICES),ridge_alpha=12,reference="64.160",actions=ACTIONS,units=METRICS,
        scope="Compare four complete available actions at entry. Fit bootstrap ridge heads to within-seed paired differences. Freeze price via five-fold, question-level source selection with equal weight for domains and original inclusion weights within paired47. Use the same price to value predicted benefits and generated costs at deployment. Mask fixed16 for non-four-option tasks. Outer held populations have no role in price or weights."))
    held={}
    for group in ("paired47","mmlu48"):
        train=[r for r in rows if r["group"]!=group];test=[r for r in rows if r["group"]==group]
        price,_=select(train);mod=fit(train);p=predict(mod,[r["question"] for r in test]);c=choose(p,price,[r["question"] for r in test])
        held[group]=dict(price=price,selected=summary(test,c),standard_price=summary(test,choose(p,.1,[r["question"] for r in test])),
            fixed={a:summary(test,np.full(len(test),i))["candidate"] for i,a in enumerate(ACTIONS)},choices={r["id"]:ACTIONS[i] for r,i in zip(test,c,strict=True)})
    price,grid=select(rows)
    frozen=register(out/"FROZEN.json",dict(registration=seal,price=price,actions=ACTIONS,model=fit(rows)))
    atomic(out/"HELD_SOURCE.json",dict(frozen=frozen,by_source=held,grid=grid,seed_order=SEEDS))
    print(frozen,price,[(g,r["price"],r["selected"]) for g,r in held.items()])

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
