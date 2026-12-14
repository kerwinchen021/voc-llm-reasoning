"""Choose an inference plan from predicted accuracy and cost on development data."""

from collections import Counter
from hashlib import sha256
import json
import re

import numpy as np

from stochastic_voc import mathqa_continuation_development as correction
from stochastic_voc import roundoff_mathqa_online as baseline
from stochastic_voc import short_path as short
from stochastic_voc.checkpoint_cost_forecast import trace_features
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings


MENU = ("short", "choice", "continue64", "continue128", "continue192", "original70")
WORDS = (r"times|multiply|product", r"divide|ratio|per",r"rate|speed|hour",r"percent|discount|profit",
         r"probability|chance",r"triangle|area|volume",r"average|mean",r"mixture|solution")


def query_features(problem):
    body, _ = problem.question.rsplit(" Answer choices are ",1)
    numbers = re.findall(r"\d+(?:\.\d+)?",body)
    indicators = [float(bool(re.search(r"\b(?:"+cue+r")\b",body,re.I))) for cue in WORDS]
    return [np.log1p(len(body)),np.log1p(len(numbers)),np.log1p(len(body.split('.'))),
            float(any('/' in x for x in correction.numeric_choices(problem.question).values())),*indicators]


def plan_observations(problem, row, original, branch):
    first = row["correct"], row["output_tokens"]
    choice = first
    continues = [first] * len(correction.CAPS)
    if branch:
        committed = row["ledger"]["prefix"]+row["ledger"]["answer"]
        scalar = branch["selected_scalar"]
        y = len(branch["letter"]["token_ids"])
        choice = ((short.score(problem,r"\boxed{"+scalar+"}"),committed+y) if scalar else
                  (first[0],first[1]+y))
        text = short.complete_box(branch["extension"]["text"])
        n = len(branch["extension"]["token_ids"])
        continues = [(short.score(problem,text),committed+n) if text and n<=cap else
                     (first[0],first[1]+min(n,cap)) for cap in correction.CAPS]
    return [first,choice,*continues,(original["correct"],original["output_tokens"])]


def acquire():
    source = correction.ROOT/"AUDIT.json"
    assert json.loads(source.read_text())["eligible_states"]==360
    records, keys, source_files = [], [], [baseline.REG, source]
    branches = {}
    for f in sorted(correction.ROOT.glob("batch-*.json")):
        source_files.append(f)
        for r in json.loads(f.read_text())["entries"]:
            key=r["problem_id"],r["seed"]
            assert key not in branches
            branches[key]=r
    cfg,_=settings(baseline.REG.with_name("controller.json"))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    x, observed_prefix, committed = [], [], []
    for row,original in correction.archived(json.loads(baseline.REG.read_text())):
        q=bank[row["problem_id"]]
        key=q.id,row["seed"]
        records.append(plan_observations(q,row,original,branches.get(key)))
        keys.append(key)
        x.append(query_features(q))
        observed_prefix.append(trace_features(q.question,row["state"])[2:])
        committed.append(row["ledger"]["prefix"])
    question_features=np.asarray(x)
    return question_features,np.c_[question_features,observed_prefix],np.asarray(committed),np.asarray(records),keys,source_files


def fit(train, data, y, penalty):
    center=data[train].mean(axis=0)
    scale=np.maximum(data[train].std(axis=0),1e-9)
    design=np.c_[np.ones(len(data)),(data-center)/scale]
    observed=design[train]
    coefficients=np.linalg.solve(observed.T@observed+np.diag(np.r_[0.,np.full(data.shape[1],penalty)]),
                                 observed.T@y[train].reshape(train.sum(),-1))
    return (design@coefficients).reshape(y.shape)


def select(theta, train, original_cost):
    prices=np.r_[0.,np.geomspace(.00004,.004,32)]
    utility=np.clip(theta[:,:,0],0.,1.)
    costs=np.maximum(1.,theta[:,:,1])
    lookup=np.arange(len(theta))
    results=[]
    for p in prices:
        a=np.argmax(utility-p*costs,axis=1)
        n=utility[lookup,a][train].mean()
        c=costs[lookup,a][train].mean()
        results.append((n,c,a,p))
    limit=.5*original_cost[train].mean()
    feasible=[x for x in results if x[1]<=limit]
    choice=max(feasible,key=lambda x:(x[0],-x[1])) if feasible else min(results,key=lambda x:x[1])
    return choice[2],choice[3]


def cross_fit(x, y, fold, penalty, original):
    actions=np.empty(len(fold),dtype=int)
    cost_predictions=np.empty(len(fold))
    prices=[]
    for i in range(5):
        train=fold!=i
        theta=fit(train,x,y,penalty)
        options,price=select(theta,train,original[:,1])
        active=~train
        actions[active]=options[active]
        cost_predictions[active]=np.maximum(1.,theta[np.flatnonzero(active),options[active],1])
        prices.append(price)
    result=y[np.arange(len(y)),actions]
    return dict(correct=int(result[:,0].sum()),tokens=int(result[:,1].sum()),prices=prices,
        by_action=dict(Counter(MENU[i] for i in actions)),
        token_wape=float(np.abs(cost_predictions-result[:,1]).sum()/result[:,1].sum()),
        accuracy_delta=float((result[:,0]-original[:,0]).mean()),
        token_saving=float(1-result[:,1].sum()/original[:,1].sum()))


def audit():
    pre, checkpoint, committed, y, keys, files=acquire()
    assert len(keys)==800 and len(set(keys))==800
    groups=sorted({q for q,_ in keys},key=lambda q:sha256(("mathqa-plan|"+q).encode()).digest())
    assignment={q:i%5 for i,q in enumerate(groups)}
    fold=np.asarray([assignment[q] for q,_ in keys])
    already_paid=y.copy()
    already_paid[:,-1,1]+=committed
    original=y[:,-1]
    outcomes={name:{str(penalty):cross_fit(x,costs,fold,penalty,original) for penalty in (32.,128.)}
              for name,x,costs in (("question_only",pre,y),("checkpoint64",checkpoint,already_paid))}
    result=dict(created_utc=utc(),questions=len(groups),states=len(keys),folds=5,development_results=outcomes,
        role="Question-grouped development evaluation of a separate budget-aware plan selector. The frozen Q checkpoint "
             "and measured branches stay fixed. Each fold fits expected quality and cost on four folds.",
        inputs={str(p):digest(p) for p in files})
    write(correction.ROOT/"QUERY_PLAN_AUDIT.json",result)
    print(json.dumps(outcomes,indent=2))


if __name__=="__main__":
    audit()
