"""Estimate whether to buy Original70 at entry from contemporaneous source action pairs."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from audit_range_fallback import solve
from collect_sciq_word_reviews import register
from fit_range_actions import freeze_fit, sources
from fit_sciq_short_purchase import folds
from fit_science_entry_q import features
from measure_stream_review import ROOT, batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from voc_baseline.grading import grade_answer

SEEDS=(103303,103307)
PRICES=(0.,.1,.25,.5,1.,2.,4.,None)


def terminal(q,c):
    text=(c["raw"].get("answer") or {}).get("text","")
    return [int(grade_answer(text,q["answer"],q["grader"]).correct),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]]


def make(k,question,pairs):
    assert set(pairs)==set(map(str,SEEDS))
    return dict(id=k,question=question,outcomes=[[pairs[str(s)]["fixed16"],pairs[str(s)]["original"]] for s in SEEDS])


def train_bank(root):
    archive={r["id"]:r for r in sources(root)}
    out=root/ROOT/"range-training-mixed/original-pairs"
    fresh=read(out/"AUDIT.json")
    rows={};pilot=[]
    for _,(panel,qs,controls,_,_) in batches(root,"source"):
        if panel!="SciQ-pilot":continue
        for q,c in zip(qs,controls,strict=True):
            k=q["id"];s=c["seed"]
            rows.setdefault(k,{})[str(s)]=dict(original=terminal(q,c),fixed16=archive[k]["outcomes"][SEEDS.index(s)][1])
    for k,ss in rows.items():pilot.append(make(k,archive[k]["question"],ss))
    assert len(pilot)==8 and set(rows).isdisjoint(fresh["states"])
    new=[make(k,archive[k]["question"],v["seeds"]) for k,v in fresh["states"].items()]
    return pilot,new


def predict(model,rows):
    items=[features(r["question"]) for r in rows]
    vector=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,vocabulary=model["vocabulary"])
    vector.idf_=np.array(model["idf"])
    z=(np.stack([v[1] for v in items])-model["mean"])/model["scale"]
    x=np.column_stack([z,vector.transform([v[0] for v in items]).toarray()])
    y=x@np.mean(model["heads"],axis=0).T+np.mean(model["intercepts"],axis=0)
    return y.reshape(len(rows),2,3)[:,1]


def apply(pred,price):
    if price is None:return np.zeros(len(pred),int)
    return (pred[:,0]-price*pred[:,1]>0).astype(int)


def report(rows,selected):
    a=np.array([r["outcomes"] for r in rows])
    actual=a[np.arange(len(rows)),:,selected,:]
    return dict(n=len(rows),bought=int(sum(selected)),candidate=actual.sum(axis=0).tolist(),
                fixed16=a[:,:,0].sum(axis=0).tolist(),original=a[:,:,1].sum(axis=0).tolist())


def freeze(root):
    out=root/ROOT/"range-training-mixed/original-pairs";old,new=train_bank(root)
    fitted={}
    for tag,group in [("eight",old),("twenty_four",old+new)]:
        ids=folds(group,4);pred=np.zeros((len(group),3))
        for j in range(4):
            test=[i for i,r in enumerate(group) if ids[r["id"]]==j]
            fitted_fold=freeze_fit([r for r in group if ids[r["id"]]!=j])
            pred[test]=predict(fitted_fold,[group[i] for i in test])
        grid=[]
        for p in PRICES:
            rep=report(group,apply(pred,p));c,o=np.array(rep["candidate"]),np.array(rep["original"])
            excess=max(0.,(2*c[:,1]/o[:,1]-1).max(),(c[:,2]/o[:,2]-1).max())
            diff=c[:,0]-o[:,0]
            rank=[-float(excess),int(diff.min()),int(diff.sum()),-int(sum(c[:,1]))]
            grid.append(dict(price=p,report=rep,rank=rank))
        fitted[tag]=dict(model=freeze_fit(group),grid=grid,selected=max(grid,key=lambda a:a["rank"]),folds=ids)
    register(out/"FROZEN.json",dict(runner=hash_file(Path(__file__)),training=hash_file(out/"AUDIT.json"),fits=fitted,
      rule="Fixed16 versus full Original70 at entry. Five question-bootstrap ridge heads as in 170-question study. Compare original 8 paired training questions against 24 at identical settings. Four question-grouped folds select price by half generated and no total increase per seed, then worst correct difference. Frozen before replay, both choices across seeds depend on prompt only."))
    print("source", {k:v["selected"] for k,v in fitted.items()})


def transfer(root):
    out=root/ROOT/"range-training-mixed/original-pairs";models=read(out/"FROZEN.json")
    word=root/ROOT/"sciq/word-numbers";short=word/"resume16-live";hashes=read(short/"AUDIT.json")["receipts"]
    bank=defaultdict(dict);questions={}
    for name,(panel,qs,cs,_,_) in panels(root,word).items():
        raw=checked_batch(short/name,hashes[name])
        for q,c,r in zip(qs,cs,raw["rows"],strict=True):
            k=q["id"]; s=r["seed"];assert k==r["id"]==c["problem_id"] and s==c["seed"]
            assert k not in models["fits"]["twenty_four"]["folds"]
            hit=int(grade_answer(r["text"],q["answer"],q["grader"]).correct)
            questions[k]=q["question"]
            bank[panel].setdefault(k,{})[str(s)]=dict(original=terminal(q,c),fixed16=[hit,r["gen"],r["total"]])
    reports={};decisions={}
    for panel,items in bank.items():
        rows=[make(k,questions[k],z) for k,z in items.items()]
        reports[panel]={};decisions[panel]={}
        for tag,m in models["fits"].items():
            use=apply(predict(m["model"],rows),m["selected"]["price"])
            reports[panel][tag]=report(rows,use);decisions[panel][tag]=[r["id"] for r,i in zip(rows,use,strict=True) if i]
        arms=np.array([r["outcomes"] for r in rows]).transpose(2,1,0,3)
        base=arms[1].sum(axis=1)
        reports[panel]["label_informed_joint_budget_feasibility"]=solve(arms[0],arms[1],base,base[:,0]+1)
    atomic(out/"TRANSFER.json",dict(independent=False,registration=hash_file(out/"FROZEN.json"),reports=reports,purchases=decisions,
         scope="Exposed science groups, recorded alternatives replayed at entry. No new branch timing. Feasibility uses outcomes of both seeds and cannot be deployed."))
    print("development",reports)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    (freeze if sys.argv[2]=="source" else transfer)(root)
