"""Cross-fit an accuracy and cost selector after the compact preference finalizer."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc
from voc_baseline.grading import extract_answer, numeric_value


ACTIONS = ("keep", "v60", "original70")
PRICES = (0., .00005, .0001, .0002, .00035, .0005, .00075, .001, .0015, .0025, None)
PENALTIES = (20., 80., 240.)


def value(text):
    try:
        return numeric_value(extract_answer(text) or "")
    except ValueError:
        return None


def observation(problem, trace):
    answer=trace.get("answer") or {}
    choices=[numeric_value(x) for x in options(problem["question"])]
    readout=trace.get("late_readout")
    before=value(answer.get("text",""))
    after=value(trace["accepted"])
    answer_features=[
        answer.get("finish_reason")=="length",before in choices,after in choices,
        before==after and before is not None,
        bool(readout),readout["margin"] if readout else 0.,
    ]
    return np.r_[features(problem),prefix_features(trace,[float(x) for x in choices]),answer_features]


def read_trials(root):
    prior=root/"mmlupro-477-route-confirmation"
    v60=root/"mmlupro-477-full-batch-development"
    short=root/"mmlupro-short-finalizer-preference-development"/"full_development"
    audits=[json.loads((p/"AUDIT.json").read_text()) for p in (prior,v60,short)]
    problems={r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    rows=[]
    records=[]
    folds={}
    for name,digest in sorted(audits[-1]["batch_hashes"].items()):
        old,medium,new=(p/"batches"/name for p in (prior,v60,short))
        for file,checksum in ((old,audits[0]["verified_batches"][name]),
                              (medium,audits[1]["batch_hashes"][name]),(new,digest)):
            assert portable_voc.hash_file(file)==checksum
        control,plain,current=(json.loads(f.read_text()) for f in (old,medium,new))
        seed,ids=current["seed"],current["ids"]
        assert (control["ids"],control["seed"])==(plain["ids"],plain["seed"])==(ids,seed)
        group=name.split("-",1)[0]
        fold=sha256(("preference-fallback-v1|"+group).encode()).digest()[0]%5
        for q,a,b,c in zip(ids,control["arms"]["original70"]["rows"],plain["rows"],current["rows"],strict=True):
            assert all((v["problem_id"],v["seed"])==(q,seed) for v in (a,b,c))
            assert q not in folds or folds[q]==fold
            folds[q]=fold
            base64=len(c["state"]["reasoning"])
            assert c["state"]["reasoning"]==b["state"]["reasoning"] and c["state"]["prompt"]==b["state"]["prompt"]
            acts=[int(c["correct"]),int(b["correct"]),int(a["correct"])]
            paid=[int(c["output_tokens"]),int(c["output_tokens"]+b["output_tokens"]-base64),
                  int(c["output_tokens"]+a["output_tokens"])]
            records.append((seed,fold,acts,paid,int(a["output_tokens"]),q))
            rows.append(observation(problems[q],c))
    assert len({(r[0],r[-1]) for r in records})==len(rows)==954
    return np.array(rows),records


def assess(guess, outcome, costs, record, indices):
    totals=defaultdict(lambda:dict(n=0,original_correct=0,correct=0,generated=0,original_generated=0,
                                   choices={name:0 for name in ACTIONS}))
    for i,action in zip(indices,guess,strict=True):
        seed,_,expected,_,orig_gen,_=record[i]
        a=totals[seed]
        a["n"]+=1
        a["original_correct"]+=expected[2]
        a["correct"]+=int(outcome[i,action])
        a["generated"]+=int(costs[i,action])
        a["original_generated"]+=orig_gen
        a["choices"][ACTIONS[action]]+=1
    for a in totals.values():
        a["delta_pp"]=100*(a["correct"]-a["original_correct"])/a["n"]
        a["generated_saving_pct"]=100*(1-a["generated"]/a["original_generated"])
    return totals


def evaluate(x,records):
    folds=np.array([r[1] for r in records])
    assert set(folds)==set(range(5))
    hit=np.array([r[2] for r in records],dtype=int)
    gen=np.array([r[3] for r in records],dtype=int)
    y=np.column_stack((hit[:,1:]-hit[:,:1],gen[:,1:]-gen[:,:1]))
    items=np.arange(len(records))
    final=np.zeros(len(records),dtype=int)
    fitted={}
    diagnostics={(p,c):np.zeros_like(final) for p in PENALTIES for c in PRICES}

    def select_action(pred, price):
        if price is None:
            return np.zeros(len(pred),dtype=int)
        utility=pred[:,:2] - price*np.maximum(pred[:,2:],32.)
        return np.argmax(np.column_stack((np.zeros(len(pred)),utility)),axis=1)

    for f in range(5):
        train=items[folds!=f]
        test=items[folds==f]
        options_=[]
        for penalty in PENALTIES:
            scores=np.zeros((len(train),4))
            for g in range(5):
                if g==f:
                    continue
                val=folds[train]==g
                scores[val]=fit_ridge(x[train[~val]],x[train[val]],y[train[~val]],penalty)
            outer=fit_ridge(x[train],x[test],y[train],penalty)
            for price in PRICES:
                diagnostics[penalty,price][test]=select_action(outer,price)
                values=assess(select_action(scores,price),hit,gen,records,train)
                saving=min(a["generated_saving_pct"] for a in values.values())
                if saving>=50:
                    options_.append((min(a["delta_pp"] for a in values.values()),saving,penalty,price))
        if options_:
            _,_,penalty,price=max(options_,key=lambda item:item[:2])
            fitted[f]=dict(penalty=penalty,price=price)
            final[test]=diagnostics[penalty,price][test]
        else:
            fitted[f]=None
    bounds={}
    for seed in SEEDS:
        own=items[[entry[0]==seed for entry in records]]
        target=max(0,int(hit[own,2].sum())+1-int(hit[own,0].sum()))
        helpful=(hit[own,1:]>hit[own,:1])
        extra=np.min(np.where(helpful,gen[own,1:]-gen[own,:1],np.inf),axis=1)
        feasible=np.sort(extra[np.isfinite(extra)])
        orig=sum(records[i][4] for i in own)
        bound=100*(1-(gen[own,0].sum()+feasible[:target].sum())/orig) if len(feasible)>=target else None
        bounds[seed]=dict(extra_correct_required=target,beneficial_questions=len(feasible),
                          cheapest_hindsight_saving_pct=bound)
    audit={
        "scope":"Paired development replay only. Conditional signals come from the paid preference short trace. "
                "Both seeds of a complete physical batch are held together. A v60 fallback charges all its "
                "terminal output after the common 64-token prefix. An Original70 fallback charges its full "
                "generation in addition to the compact path. Adaptive batch shapes, total tokens, and wall "
                "time need a fresh online measurement.",
        "nested":assess(final,hit,gen,records,items),
        "incumbent":assess(np.zeros(len(items),dtype=int),hit,gen,records,items),
        "fitted":fitted,
        "oracle":bounds,
        "descriptive":{str(k):assess(v,hit,gen,records,items) for k,v in diagnostics.items()},
    }
    return audit


if __name__=="__main__":
    root=Path(sys.argv[1])
    x,records=read_trials(root)
    receipt=evaluate(x,records)
    receipt["source_sha256"]=portable_voc.hash_file(root/"mmlupro-short-finalizer-preference-development"/
                                                    "full_development"/"AUDIT.json")
    receipt["runner_sha256"]=portable_voc.hash_file(Path(__file__))
    path=root/"mmlupro-short-finalizer-preference-development"/"full_development"/"FALLBACK_DEVELOPMENT.json"
    path.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({k:receipt[k] for k in ("nested","incumbent","fitted","oracle")},indent=2))
