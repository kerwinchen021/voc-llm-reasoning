"""Freeze source-trained action values at the first paid in-stream review."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collect_sciq_word_reviews import register
from measure_stream_review import FIRST,ROOT,SEEDS,STUDY,batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer

PRICES=(.1,.25,.5,1.,2.,4.,None)


def review_cost(obs):
    return np.array([sum(d["generated"] for d in obs["draws"]),sum(d["submitted"]+d["generated"] for d in obs["draws"])])


def features(question,prompt,early,terminal):
    logits=np.array([np.array(d["logits"])[np.argsort(d["order"])] for d in early["draws"]])
    logits-=logits.mean(axis=1,keepdims=True)
    p=np.exp(logits-logits.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    fused=logits.mean(axis=0);order=np.argsort(fused)
    return np.r_[np.log1p(prompt),np.log1p(len(question)),early["kept"]/FIRST,terminal,
                 np.sort(fused),np.diff(np.sort(logits,axis=1)[:,-2:]).ravel(),
                 logits[0].argmax()==logits[1].argmax(),abs(p[0]-p[1]).sum(),p[:,order[-1]]]


def menu(v,c,row):
    k=v["id"];a=row["early"];b=row["late"];prompt=row["prompt"];vals=options(v["question"])
    grade=lambda txt:int(grade_answer(txt,v["answer"],v["grader"]).correct)
    first=a["kept"]+1+np.array([0,prompt])+review_cost(a)
    stop=np.r_[grade(r"\boxed{"+vals[a["choice"]]+"}"),first+a["emit"]]
    if b is None:late=stop.copy()
    else:late=np.r_[grade(r"\boxed{"+vals[b["choice"]]+"}"),first+b["kept"]-a["kept"]+review_cost(b)+b["emit"]]
    base=np.array([grade((c["raw"].get("answer") or {}).get("text","")),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]])
    restart=base+np.r_[0,first]
    return dict(id=k,seed=c["seed"],x=features(v["question"],prompt,a,row["terminal"]),matrix=np.stack([stop,late,restart]),original=base,terminal=row["terminal"])


def records(root,role):
    out=root/ROOT/STUDY/role;receipts=read(out/"RECEIPTS.json");rows=[]
    for name,(panel,qs,ctrl,seconds,h) in batches(root,role):
        rec=checked_batch(out/name,receipts["batches"][name]);assert rec["source"]==h
        for v,c in zip(qs,ctrl,strict=True):
            assert v["id"]==c["problem_id"]
            rows.append(dict(menu(v,c,rec["rows"][v["id"]]),panel=panel))
    return rows


def fit(rows):
    keys=sorted({r["id"] for r in rows});by_key={k:i for i,k in enumerate(keys)}
    index=[by_key[r["id"]] for r in rows]
    assert np.all(np.bincount(index)==2)
    x=np.stack([r["x"] for r in rows]);scale=StandardScaler().fit(x);x=scale.transform(x)
    y=np.array([r["matrix"] for r in rows],float);y-=y[:,:1].copy();y[:,:,1:]/=1024.
    heads=[]
    for j in range(5):
        samples=np.random.default_rng(7001+j).choice(len(keys),len(keys),replace=True)
        w=np.bincount(samples,minlength=len(keys))[index]/2
        m=Ridge(alpha=20).fit(x,y.reshape(len(rows),9),sample_weight=w)
        heads.append(dict(coef=m.coef_.tolist(),bias=m.intercept_.tolist()))
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads)


def predict(model,x):
    z=(np.asarray(x)-model["mean"])/model["scale"]
    return np.mean([z@np.asarray(h["coef"]).T+h["bias"] for h in model["heads"]],axis=0).reshape(-1,3,3)


def choose(pred,price,terminal):
    if price is None:return np.zeros(len(pred),int)
    u=pred[:,:,0]-price*np.maximum(pred[:,:,1],0)
    u[np.asarray(terminal,dtype=bool),1]=-np.inf
    return u.argmax(axis=1)


def summary(rows,ix):
    ss={}
    for s in SEEDS:
        groups=[(r,a) for r,a in zip(rows,ix,strict=True) if r["seed"]==s]
        vals=np.array([r["matrix"][a] for r,a in groups]);base=np.array([r["original"] for r,_ in groups])
        actual=vals.sum(axis=0);control=base.sum(axis=0);n=len(vals)
        delta=vals[:,0]-base[:,0]
        ci=np.quantile(delta[np.random.default_rng(103313).integers(0,n,(20000,n))].mean(axis=1)*100,[.025,.975])
        ss[str(s)]=dict(n=n,actual=actual.tolist(),control=control.tolist(),actions=np.bincount([a for _,a in groups],minlength=3).tolist(),
               delta_pp=100*(actual[0]-control[0])/n,accuracy_paired95=ci.tolist(),
               savings=(100*(1-actual[1:]/control[1:])).tolist())
    return ss


def run(root,role):
    study=root/ROOT/STUDY;rows=records(root,role);x=np.stack([r["x"] for r in rows]);terminal=[r["terminal"] for r in rows]
    if role=="source":
        folds=np.array([int.from_bytes(sha256(r["id"].encode()).digest()[:4],"big")%5 for r in rows]);oof=np.zeros((len(rows),3,3))
        for f in range(5):
            oof[folds==f]=predict(fit([r for j,r in enumerate(rows) if folds[j]!=f]),x[folds==f])
        trials=[summary(rows,choose(oof,p,terminal)) for p in PRICES]
        feasible=[i for i,t in enumerate(trials) if all(v["savings"][0]>=50 and v["savings"][1]>=0 for v in t.values())]
        def rank(i):
            values=trials[i].values();return min(v["delta_pp"] for v in values),sum(v["actual"][0] for v in values),-sum(v["actual"][2] for v in values)
        best=max(feasible,key=rank)
        frozen=dict(model=fit(rows),price=PRICES[best],source=hash_file(study/role/"RECEIPTS.json"),runner=hash_file(Path(__file__)),
                    train_ids=sorted(set(r["id"] for r in rows)),source_cv=trials[best],trials=[dict(price=p,by_seed=t) for p,t in zip(PRICES,trials,strict=True)])
        register(study/"FROZEN.json",frozen);print("price",PRICES[best],trials[best]);return
    frozen=read(study/"FROZEN.json")
    assert set(frozen["train_ids"]).isdisjoint(r["id"] for r in rows)
    picks=choose(predict(frozen["model"],x),frozen["price"],terminal);by_panel={}
    for panel in sorted(set(r["panel"] for r in rows)):
        mask=np.array([r["panel"]==panel for r in rows])
        rr=[r for r in rows if r["panel"]==panel]
        by_panel[panel]=dict(routed=summary(rr,picks[mask]),always_stop=summary(rr,np.zeros(len(rr),int)),
                             always_continue=summary(rr,np.ones(len(rr),int)))
    atomic(study/"TRANSFER.json",dict(frozen=hash_file(study/"FROZEN.json"),source=hash_file(study/role/"RECEIPTS.json"),independent=False,by_panel=by_panel))
    for k,v in by_panel.items():print(k,[(z["actual"],z["actions"]) for z in v["routed"].values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2])
