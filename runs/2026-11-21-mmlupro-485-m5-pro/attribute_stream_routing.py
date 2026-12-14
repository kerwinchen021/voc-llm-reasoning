"""Separate gain errors, budget errors and allocation quality at matched realized spend."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from allocate_stream_budget import allocate,assignments
from fit_stream_review import predict,summary,review_cost
from fit_stream_second_decision import dataset
from measure_stream_review import ROOT,SEEDS,STUDY
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def allocate_diagnostic(rows,scores,true_gain,true_cost):
    n=len(rows);ix=np.arange(n);m=np.stack([r["matrix"] for r in rows]);early=m[:,0,1:]
    if true_cost:
        bills=m[:,:,1:];original=np.array([r["original"][1:] for r in rows])
    else:
        emit=np.array([r["early"]["emit"] for r in rows])
        bills=np.maximum(early[:,None,:]-emit[:,None,None],early[:,None,:]+1024*scores[:,:,1:]);bills[:,0]=early
        original=np.maximum(1,bills[:,2]-early+emit[:,None])
        original[:,1]=np.maximum(original[:,1],original[:,0]+np.array([r["prompt"] for r in rows]))
    gains=m[:,:,0]-m[:,:1,0] if true_gain else scores[:,:,0]
    choices=assignments(n);prices=bills[ix,choices].sum(axis=1)
    valid=(prices<=original.sum(axis=0)*[.5,1.]).all(axis=1)&~((choices==1)&[r["terminal"] for r in rows]).any(axis=1)
    if not np.any(valid):return np.zeros(n,int),True
    objective=gains[ix,choices].sum(axis=1)-.1*prices[:,0]/1024
    return choices[np.argmax(np.where(valid,objective,-np.inf))],False


def matched_random(rows,chosen):
    sim=10000;rng=np.random.default_rng(103319);vals=np.zeros((sim,3),int)
    for batch in sorted({r["batch"] for r in rows}):
        for flag in (False,True):
            ix=[i for i,r in enumerate(rows) if r["batch"]==batch and r["terminal"]==flag]
            if not ix:continue
            a=chosen[ix];m=np.stack([rows[i]["matrix"] for i in ix])
            shuffled=a[np.argsort(rng.random((sim,len(ix))),axis=1)]
            vals+=m[np.arange(len(ix)),shuffled].sum(axis=1)
    observed=np.sum([r["matrix"][a] for r,a in zip(rows,chosen,strict=True)],axis=0)
    valid=np.all(abs(vals[:,1:]/observed[1:]-1)<=.025,axis=1)
    matched=vals[valid,0]
    return dict(n=len(rows),observed=observed.tolist(),draws=sim,within_tolerance=int(sum(valid)),
                random_mean=float(matched.mean()) if matched.size else None,
                random_95=np.quantile(matched,[.025,.975]).tolist() if matched.size else None)


def run(root):
    study=root/ROOT/STUDY;rows=dataset(root,"transfer");frozen=read(study/"FROZEN.json");groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r["batch"]].append(i)
    pred=predict(frozen["model"],[r["x"] for r in rows])
    prior=read(study/"transfer/BATCH_REPLAY.json")
    results={};random={}
    for tg,tc,name in ((False,False,"predicted"),(False,True,"true_cost_only"),(True,False,"true_gain_only"),(True,True,"both_known")):
        ix=np.zeros(len(rows),int);invalid=[]
        for batch,indices in groups.items():
            select,no_feasible=allocate_diagnostic([rows[i] for i in indices],pred[indices],tg,tc)
            ix[indices]=select
            if no_feasible:invalid.append(batch)
            if name=="predicted":assert select.tolist()==prior["batches"][batch]["actions"]
        panels={}
        for panel in sorted({r["panel"] for r in rows}):
            inds=[i for i,r in enumerate(rows) if r["panel"]==panel]
            panels[panel]=summary([rows[i] for i in inds],ix[inds])
            if name=="predicted":
                random[panel]={}
                for s in SEEDS:
                    sel=[i for i in inds if rows[i]["seed"]==s]
                    random[panel][str(s)]=matched_random([rows[i] for i in sel],ix[sel])
        results[name]=dict(by_panel=panels,no_feasible=invalid)
    atomic(study/"ATTRIBUTION.json",dict(independent=False,source=hash_file(study/"transfer/BATCH_REPLAY.json"),
        conditions=results,resource_matched_random=random,
        scope="Retrospective exposed transfer only. True-cost condition reveals every path bill and baseline budget, true-gain condition reveals action correctness. No new policy selected on these labels. Random comparator preserves action counts in each incoming batch and terminal stratum; compares saved component returns within 2.5 percent on both actual generated and actual total tokens, not a deployed equal-cost test."))
    for p in random:
        print(p,{k:[s["actual"][0] for s in v["by_panel"][p].values()] for k,v in results.items()},
              [(v["random_mean"],v["within_tolerance"]) for v in random[p].values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
