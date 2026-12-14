"""Select a causal early exit on source OOF predictions before applying to exposed panels."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from audit_option_trajectory import ROOT, STUDY, collect
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

CAPS = (96,160,224,320,512,None)
MARGINS = (0.25,0.75,1.5,3.,6.)
SEEDS = (103303,103307)


def train(rows):
    keys=sorted({r["id"] for r in rows})
    x=[]; y=[]; ids=[]; weights=[]
    for r in rows:
        for state in r["states"]:
            a=state["x"]
            x.extend(a)
            y.extend(np.arange(len(a))==r["gold"])
            ids.extend([keys.index(r["id"])]*len(a))
            weights.extend([1/(len(r["states"])*len(a))]*len(a))
    weights=np.asarray(weights);ids=np.asarray(ids)
    coefs=[]
    for j in range(5):
        sample=np.random.default_rng(7733+j).integers(len(keys),size=len(keys))
        w=weights*np.bincount(sample,minlength=len(keys))[ids]
        model=LogisticRegression(C=1.,max_iter=300)
        model.fit(x,y,sample_weight=w)
        coefs.append(model.coef_[0].tolist())
    return coefs


def predict(rows, heads):
    for r in rows:
        for state in r["states"]:
            logits=(state["x"]@np.asarray(heads).T).mean(axis=1)
            order=np.argsort(-logits,kind="stable")
            state["choice"]=int(order[0])
            state["margin"]=float(logits[order[0]]-logits[order[1]])


def choose(row,margin,cap):
    for s in row["states"]:
        if s["margin"]>=margin or (cap is not None and s["n"]>=cap):
            i=s["choice"]
            g=s["n"]+row["emit"][i]+1
            return dict(hit=int(i==row["gold"]),gen=g,total=g+s["sub"],stage=s["stage"],at=s["n"],choice=i)
    return dict(hit=row["orig"],gen=row["gen"],total=row["total"],stage="original",at=None,choice=None)


def summarize(rows,settings):
    scores={}
    for r in rows:
        p=choose(r,*settings)
        s=scores.setdefault(str(r["seed"]),Counter())
        s.update(n=1,correct=p["hit"],base=r["orig"],gen=p["gen"],total=p["total"],base_gen=r["gen"],base_total=r["total"],
                 fixed=int(p["hit"]>r["orig"]),spoiled=int(p["hit"]<r["orig"]))
        s[p["stage"]]+=1
    return scores


def fit(root):
    out=root/ROOT/STUDY/"trajectory"
    rows,refs=collect(root,"source")
    folds={k:int(sha256(k.encode()).hexdigest(),16)%5 for k in {r["id"] for r in rows}}
    for fold in range(5):
        train_rows=[r for r in rows if folds[r["id"]]!=fold]
        test=[r for r in rows if folds[r["id"]]==fold]
        predict(test,train(train_rows))
    grid=[]
    for m in MARGINS:
        for cap in CAPS:
            result=summarize(rows,(m,cap))
            gaps=[s["correct"]-s["base"] for s in result.values()]
            excess=max(max(0,2*s["gen"]/s["base_gen"]-1,s["total"]/s["base_total"]-1) for s in result.values())
            rank=[-excess,min(gaps),sum(gaps),-sum(s["gen"] for s in result.values())]
            grid.append(dict(margin=m,cap=cap,rank=rank,results=result))
    winner=max(grid,key=lambda item:item["rank"])
    model=dict(runner=hash_file(Path(__file__)),audit=hash_file(Path(__file__).with_name("audit_option_trajectory.py")),
        source=refs,folds=folds,selected=winner,grid=grid,heads=train(rows),independent=False,
        rule="Five bootstrap option-shared logistic heads. Mean logit, top-two margin, first eligible checkpoint or forced cap. Original70 if no exit. Select on held-question predictions, prioritize both cost budgets then worst-seed gain. All prompts submitted through the exit, one lookahead and boxed suffix billed. Replay costs, no deployed wall time.")
    register(out/"FROZEN.json", model)
    print("source",winner,flush=True)


def transfer(root):
    out=root/ROOT/STUDY/"trajectory"
    model=read(out/"FROZEN.json");assert model["runner"]==hash_file(Path(__file__))
    rows,refs=collect(root,"transfer")
    assert set(model["folds"]).isdisjoint(r["id"] for r in rows)
    predict(rows,model["heads"])
    cfg=model["selected"]["margin"],model["selected"]["cap"]
    reports={}
    for p in sorted({r["panel"] for r in rows}):
        group=[r for r in rows if r["panel"]==p]
        reports[p]=summarize(group,cfg)
    atomic(out/"TRANSFER.json",dict(independent=False,frozen=hash_file(out/"FROZEN.json"),refs=refs,reports=reports,
        choices=[dict(id=r["id"],seed=r["seed"],panel=r["panel"],**choose(r,*cfg)) for r in rows]))
    print("development",reports)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    (fit if sys.argv[2]=="source" else transfer)(root)
