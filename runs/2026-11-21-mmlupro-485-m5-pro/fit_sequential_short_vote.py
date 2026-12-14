"""Learn whether to buy a second short draft, then act on the two observed drafts."""
from collections import Counter
from pathlib import Path
import argparse
import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_action_training_phase1 import SEEDS, folds, phase1_data
from fit_first_state_evidence import features as literal_features
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc

PRICES = (0., .125, .25, .5, 1., 2.)
FIRST = ("accept_first", "original70", "buy_second")
SECOND = ("accept_first", "accept_second", "original70", "complete_vote")


def observe(question, draw):
    offered = options(question)
    score = draw["readout"]
    value = draw["value"]
    support = literal_features(question, draw["draft"], offered)[offered.index(value)]
    return np.r_[score is None, 0 if score is None else score["margin"], draw["finish"] == "length",
                 len(draw["draft_ids"])/96, draw["prompt_tokens"]/256, support]


def observe_second(question, first, second, x):
    y = observe(question, second)
    return np.r_[x, y, first["value"]==second["value"], x[1]-y[1]]


def parse(q, v, c, fallback):
    ds=v["draws"];a,b=ds[:2]
    assert len(ds)==(2 if a["value"]==b["value"] else 3)
    assert all(r["id"]==q["id"] for r in ds) and c["problem_id"]==v["id"]==q["id"] and c["seed"]==v["seed"]
    def score(draw):
        return int(grade_answer(r"\boxed{"+draw["value"]+"}",q["answer"],q["grader"]).correct)
    def costs(draws):
        gen=sum(d["gen"] for d in draws)
        return np.array([0,gen,gen+sum(d["sub"] for d in draws)])
    def baseline(r):
        return np.array([int(r["correct"]),r["output_tokens"],r["output_tokens"]+r["input_tokens_submitted"]])
    cf=baseline(c)
    one=costs(ds[:1]);two=costs(ds[:2]);all_vote=costs(ds)
    assert (fallback is not None)==(v["action"]=="original_tiebreak")
    if fallback is not None:
        t=baseline(fallback)
        assert t[0]==int(v["correct"])
        all_vote+=t
    all_vote[0]=int(v["correct"])
    stop1=one.copy();stop1[0]=score(a)
    post_two=np.stack([two.copy(),two.copy(),two+cf,all_vote])
    post_two[0,0]=score(a);post_two[1,0]=score(b)
    x=observe(q["question"],a);y=observe_second(q["question"],a,b,x)
    return dict(id=q["id"],seed=c["seed"],x=x,y=y,first=np.stack([stop1,one+cf]),second=post_two,control=cf)


def load(root, completed=None):
    if completed is not None:
        phase1_data(root/"mmlu-next-action-training",completed)
        paths=[root/"mmlu-next-action-training/cohort.jsonl"];directory=completed;field="short_vote"
    else:
        ds=root/"arc-author-train-numeric-development";paths=[]
        for info in read(ds/"AUDIT.json")["panels"].values():
            f=ds/info["file"];assert portable_voc.hash_file(f)==info["roster_sha256"];paths.append(f)
        directory=root/"arc-short-vote-development";field="vote"
    questions={q["id"]:q for f in paths for q in map(json.loads,f.read_text().splitlines())}
    audit=directory/"AUDIT.json";rows=[]
    for file,h in sorted(read(audit)["receipts"].items()):
        batch=checked_batch(directory/"batches"/file,h);vote=batch["arms"][field];control=batch["arms"]["original70"]
        fb={r["problem_id"]:r for r in (vote["fallback"] or {"rows":[]})["rows"]}
        block=[parse(questions[i],v,c,fb.get(i)) for i,v,c in zip(batch["ids"],vote["rows"],control["rows"],strict=True)]
        cost=np.stack([r["second"][-1] for r in block]).sum(axis=0)
        assert cost[1]==vote["generated"] and cost[2]==vote["submitted"]+vote["generated"]
        rows.extend(block)
    assert len(rows)==2*len(questions) and len({(r["id"],r["seed"]) for r in rows})==len(rows)
    return rows,portable_voc.hash_file(audit)


def matrices(rows):
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}


def fit_head(x, values, price):
    scaler=StandardScaler().fit(x)
    utility=values[:,:,0]-price*values[:,:,1]/1024
    relative=utility-utility[:,:1]
    model=Ridge(alpha=20.).fit(scaler.transform(x),relative)
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_.tolist(),intercept=model.intercept_.tolist())


def choices(head,x):
    z=(x-np.asarray(head["mean"]))/head["scale"]
    return (z@np.asarray(head["coef"]).T+head["intercept"]).argmax(axis=1)


def partition(ids,count,salt):
    keys,inv=np.unique(ids,return_inverse=True)
    return folds(keys,count,salt)[inv]


def fit(d,train,price):
    # Use question-held-out second-stage decisions to label "buy second" on
    # the training rows. Only the first draft is visible to the first-stage head.
    groups=partition(d["id"][train],3,"backward")
    pick=np.empty(len(train),dtype=int)
    for k in range(3):
        a,b=train[groups!=k], train[groups==k]
        head=fit_head(d["y"][a],d["second"][a],price)
        pick[groups==k]=choices(head,d["y"][b])
    targets=np.concatenate([d["first"][train],d["second"][train,pick][:,None,:]],axis=1)
    return dict(price=price,first=fit_head(d["x"][train],targets,price),
                second=fit_head(d["y"][train],d["second"][train],price))


def apply(d,model,ix):
    if model=="accept_first":
        a=np.zeros(len(ix),dtype=int);b=np.full(len(ix),-1)
    else:
        a=choices(model["first"],d["x"][ix]);b=np.full(len(ix),-1)
        activate=a==2
        if activate.any():b[activate]=choices(model["second"],d["y"][ix[activate]])
    vals=d["first"][ix,np.minimum(a,1)].copy()
    activate=a==2
    vals[activate]=d["second"][ix[activate],b[activate]]
    return a,b,vals


def summarize(d,ix,vals):
    result={}
    for s in SEEDS:
        mask=d["seed"][ix]==s
        correct,gen,total=map(int,vals[mask].sum(axis=0));c,g,t=map(int,d["control"][ix[mask]].sum(axis=0))
        result[str(s)]=dict(n=int(mask.sum()),correct=correct,generated=gen,total=total,
                            control_correct=c,control_generated=g,control_total=t)
    return result


def tune(d,train):
    groups=partition(d["id"][train],4,"price")
    options=[]
    for p in ("accept_first",*PRICES):
        vals=np.empty((len(train),3),dtype=int)
        for k in range(4):
            a,b=train[groups!=k],train[groups==k]
            model=p if p=="accept_first" else fit(d,a,p)
            vals[groups==k]=apply(d,model,b)[2]
        ss=summarize(d,train,vals).values()
        rank=(-max(max(0,2*r["generated"]/r["control_generated"]-1) for r in ss),
              min(r["correct"]-r["control_correct"] for r in ss),sum(r["correct"] for r in ss),-sum(r["total"] for r in ss))
        options.append((rank,p))
    return max(options,key=lambda item:item[0])[1]


def run(root,completed):
    rows,digest=load(root,completed);d=matrices(rows);indices=np.arange(len(rows))
    folds_=partition(d["id"],5,"sequential-outer")
    selected=np.empty((len(rows),3),dtype=int);decisions=[];models={}
    for k in range(5):
        train,test=indices[folds_!=k],indices[folds_==k]
        price=tune(d,train);model=price if price=="accept_first" else fit(d,train,price)
        first,second,selected[test]=apply(d,model,test)
        models[k]=model
        for i,a,b in zip(test,first,second,strict=True):
            decisions.append(dict(id=rows[i]["id"],seed=rows[i]["seed"],fold=k,first=FIRST[a],second=None if b<0 else SECOND[b]))
    price=tune(d,indices);model=price if price=="accept_first" else fit(d,indices,price)
    src=completed or root/"arc-short-vote-development"
    report=dict(independent=False,seeds=SEEDS,by_seed=summarize(d,indices,selected),always_first=summarize(d,indices,d["first"][:,0]),
                always_vote=summarize(d,indices,d["second"][:,-1]),steps=decisions,outer_models=models,refit=model,source_sha256=digest,
                runner_sha256=portable_voc.hash_file(Path(__file__)),scope="By-question nested replay on existing trajectories. A second short draw is paid only when ordered; completing the vote reuses both draws. All original restarts repay their full prompt and generation. Corpus-specific actions and decoding may change when rebatched. Inner out-of-fold second-stage decisions supply first-stage training targets. Q utility includes generated tokens; full input and token totals recorded separately.")
    if completed:
        arc,source=load(root);ad=matrices(arc);ii=np.arange(len(arc))
        assert set(ad["id"]).isdisjoint(d["id"])
        _,_,vals=apply(ad,model,ii)
        report["arc_transfer"]=dict(source=source,summary=summarize(ad,ii,vals))
    atomic(src/"SEQUENTIAL_POLICY.json",report)
    print(report["by_seed"],Counter(r["first"] for r in decisions),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path)
    parser.add_argument("--completed-phase1",type=Path);args=parser.parse_args();run(args.root,args.completed_phase1)
