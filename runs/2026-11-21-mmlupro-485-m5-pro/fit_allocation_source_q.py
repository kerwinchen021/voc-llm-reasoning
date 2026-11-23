"""Fit a prompt-only Q for two equal-cap allocations, holding out each entire training population."""
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from audit_option_trajectory import NUMBER,parsed
from buy_native_answer import ROOT,SEEDS
from collect_sciq_word_reviews import register
from measure_capped_original_tail import source
from measure_stream_review import batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_sciq_numeric_training import stem

PRICE=0.1
ACTIONS=("64.160","128.96")


def features(question):
    text=stem(question)
    ns=[abs(float(v)) for m in NUMBER.finditer(text) if (v:=parsed(m.group())) is not None]
    offered=[float(parsed(v)) for v in options(question)]
    return np.array([np.log1p(len(text)),np.log1p(len(text.split())),np.log1p(len(ns)),np.log1p(len(set(ns))),
        np.log1p(max(ns,default=0)),len(offered),np.log1p(max(offered)-min(offered)),
        np.log1p(min(map(abs,offered))),np.mean([v!=int(v) for v in offered]),sum(c in "+-*/=×÷" for c in text)])


def group(name,questions,matrix,original):
    rows=[]
    for k,qs in sorted(matrix.items()):
        v=np.array([[qs[str(s)][a] for a in ACTIONS] for s in SEEDS])
        rows.append(dict(id=k,group=name,x=features(questions[k]["question"]),v=v,o=np.array([original[k][str(s)]["original"] for s in SEEDS])))
    return rows


def fit(rows):
    x=np.stack([r["x"] for r in rows])
    y=np.stack([r["v"][:,1]-r["v"][:,0] for r in rows]).mean(axis=1)
    y[:,1:]/=1024
    labels=[r["group"] for r in rows]
    weights=np.array([1/labels.count(v) for v in labels])
    scale=StandardScaler().fit(x,sample_weight=weights)
    x=np.clip(scale.transform(x),-4,4)
    heads=[]
    for j in range(5):
        # A bootstrap unit is one whole question with both matched seeds.
        ix=np.random.default_rng(15767+j).choice(len(rows),len(rows),replace=True,p=weights/weights.sum())
        ridge=Ridge(alpha=12).fit(x[ix],y[ix])
        heads.append(dict(weights=ridge.coef_.tolist(),bias=ridge.intercept_.tolist()))
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads,price_per_1024_generated=PRICE)


def evaluate(model,rows):
    x=np.clip((np.stack([r["x"] for r in rows])-model["mean"])/model["scale"],-4,4)
    delta=np.mean([x@np.array(h["weights"]).T+h["bias"] for h in model["heads"]],axis=0)
    choices=(delta[:,0]-model["price_per_1024_generated"]*delta[:,1]>0).astype(int)
    v=np.stack([r["v"] for r in rows]);selected=v[np.arange(len(rows)),:,choices,:]
    return dict(n=len(rows),long=int(sum(choices)),candidate=selected.sum(axis=0).tolist(),
        short=v[:,:,0].sum(axis=0).tolist(),long_fixed=v[:,:,1].sum(axis=0).tolist(),
        original=np.stack([r["o"] for r in rows]).sum(axis=0).tolist(),
        choices={r["id"]:int(c) for r,c in zip(rows,choices,strict=True)})


def run(root):
    parent=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    split=parent/"budget-split"
    q,_=source(root)
    mmlu={q["id"]:q for _,(panel,qs,_,_,_) in batches(root,"source") if panel=="MMLU" for q in qs}
    archived=read(split/"mmlu-author-training/AUDIT.json")["rows"]
    rows=group("paired47",q,read(split/"AUDIT.json")["matrix"],read(parent/"AUDIT.json")["matrix"])
    rows+=group("mmlu96",mmlu,archived,archived)
    assert len(rows)==len({r["id"] for r in rows})==143
    out=split/"source-q";out.mkdir(exist_ok=True)
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source47=hash_file(split/"AUDIT.json"),
        source96=hash_file(split/"mmlu-author-training/AUDIT.json"),seeds=list(SEEDS),actions=list(ACTIONS),
        price=PRICE,group_weight="equal populations, then equal observed questions",ridge_alpha=12,bootstrap=5,
        scope="Prompt-only. Predict the mean same-seed delta in correctness, generated and total costs. Select long if mean predicted correctness gain exceeds 0.1 times added generated tokens/1024. Leave each entire source population out. No target labels used. This is a training transport diagnostic; deployment requires complete policy replay and fresh evaluation."))
    tests={}
    for name in ("paired47","mmlu96"):
        model=fit([r for r in rows if r["group"]!=name])
        tests[name]=evaluate(model,[r for r in rows if r["group"]==name])
    model=fit(rows)
    seal_model=register(out/"FROZEN.json",dict(registration=seal,actions=list(ACTIONS),model=model))
    atomic(out/"HELD_SOURCE.json",dict(frozen=seal_model,report=tests,seed_order=SEEDS,metrics=["correct","generated","total"]))
    print(seal_model,[(k,v["long"],v["candidate"]) for k,v in tests.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
