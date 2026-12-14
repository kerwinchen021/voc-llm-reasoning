"""Fit a design-weighted entry Q and compare mean with paired worst-seed utility targets."""
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collect_sciq_word_reviews import register
from fit_range_actions import sources
from fit_range_original_pairs import PRICES, ROOT, apply, folds, make, report, train_bank
from fit_science_entry_q import features
from fit_shared_prefix_purchase import collect
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def fit(rows,kind):
    parts=[features(r["question"]) for r in rows]
    w=np.array([r["weight"] for r in rows]);w=w/w.mean()
    scaler=StandardScaler().fit([v[1] for v in parts],sample_weight=w)
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    text=words.fit_transform([v[0] for v in parts]).toarray()
    x=np.column_stack([scaler.transform([v[1] for v in parts]),text])
    vals=np.array([r["outcomes"] for r in rows],float)
    gain=vals[:,:,1]-vals[:,:,0];y=gain.mean(axis=1)
    if kind=="paired_min":y[:,0]=gain[:,:,0].min(axis=1)
    y[:,1:]/=1024
    coefs=[];bias=[]
    for j in range(5):
        ix=np.random.default_rng(7001+j).choice(len(rows),len(rows),p=w/w.sum(),replace=True)
        model=Ridge(alpha=20).fit(x,y,sample_weight=np.bincount(ix,minlength=len(rows)))
        coefs.append(model.coef_.tolist());bias.append(model.intercept_.tolist())
    return dict(vocabulary=words.vocabulary_,idf=words.idf_.tolist(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),heads=coefs,bias=bias)


def forecast(model,rows):
    parts=[features(r["question"]) for r in rows]
    tf=TfidfVectorizer(vocabulary=model["vocabulary"],ngram_range=(1,2),sublinear_tf=True)
    tf.idf_=np.array(model["idf"])
    nums=(np.stack([v[1] for v in parts])-model["mean"])/model["scale"]
    x=np.column_stack([nums,tf.transform([v[0] for v in parts]).toarray()])
    return x@np.mean(model["heads"],axis=0).T+np.mean(model["bias"],axis=0)


def source(root,out):
    old,new=train_bank(root);rows=[dict(r,weight=1.) for r in old+new];archive={r["id"]:r for r in sources(root)}
    more=read(out/"AUDIT.json")
    for k,z in more["by_id"].items():
        rows.append(dict(make(k,archive[k]["question"],z["outcomes"]),weight=1/z["inclusion"]))
    assert len(set(r["id"] for r in rows))==len(rows) and abs(sum(r["weight"] for r in rows)-170)<1.e-7
    cv=folds(rows,5);weights=np.array([r["weight"] for r in rows]);a=np.array([r["outcomes"] for r in rows])
    agg=lambda v:np.einsum("q,qsc->sc",weights,v)
    orig=agg(a[:,:,1]);models={}
    for kind in ("mean","paired_min"):
        pred=np.zeros((len(rows),3))
        for k in range(5):
            ix=[i for i,r in enumerate(rows) if cv[r["id"]]==k]
            pred[ix]=forecast(fit([r for r in rows if cv[r["id"]]!=k],kind),[rows[i] for i in ix])
        grid=[]
        for p in PRICES:
            use=apply(pred,p);c=agg(a[np.arange(len(rows)),:,use,:])
            excess=max(0.,(2*c[:,1]/orig[:,1]-1).max(),(c[:,2]/orig[:,2]-1).max())
            diff=c[:,0]-orig[:,0];rank=[-float(excess),float(diff.min()),float(diff.sum()),-float(c[:,1].sum())]
            grid.append(dict(price=p,estimated=c.tolist(),rank=rank,bought=int(use.sum())))
        models[kind]=dict(model=fit(rows,kind),selected=max(grid,key=lambda z:z["rank"]),grid=grid)
    register(out/"REFIT_FROZEN.json",dict(runner=hash_file(Path(__file__)),source=hash_file(out/"AUDIT.json"),
        folds=cv,models=models,weighted_original=orig.tolist(),
        rule="Every previously measured question represents itself; stratified sample represents remaining 146. Separate mean accuracy delta versus minimum paired delta as target, equal seed mean for cost. Same 5-head ridge, OOF pricing and deployment score. No target labels used for fitting."))
    print({k:v["selected"] for k,v in models.items()})


def transfer(root,out):
    m=read(out/"REFIT_FROZEN.json")
    word=root/ROOT/"sciq/word-numbers"
    from run_resume16_transfer import panels
    question={q["id"]:q["question"] for _,(_,qs,*_) in panels(root,word).items() for q in qs}
    values=collect(root,"transfer")
    panels_report={}
    for p in sorted(set(v["panel"] for v in values)):
        bank={}
        for v in values:
            if v["panel"]==p:bank.setdefault(v["id"],{})[str(v["seed"])]=dict(zip(("fixed16","original"),v["outcomes"].tolist()))
        rows=[make(k,question[k],z) for k,z in bank.items()]
        assert set(bank).isdisjoint(m["folds"])
        panels_report[p]={}
        for kind,model in m["models"].items():
            use=apply(forecast(model["model"],rows),model["selected"]["price"])
            panels_report[p][kind]=dict(report(rows,use),purchases=[r["id"] for r,i in zip(rows,use,strict=True) if i])
    atomic(out/"REFIT_TRANSFER.json",dict(independent=False,frozen=hash_file(out/"REFIT_FROZEN.json"),reports=panels_report))
    print(panels_report)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve();out=root/ROOT/"range-training-mixed/original-pairs/stratified"
    (source if sys.argv[2]=="source" else transfer)(root,out)
