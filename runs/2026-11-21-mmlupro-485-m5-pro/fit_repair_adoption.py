"""Fit the decision to buy a repair and the separate decision to adopt its answer."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from fit_phase2_repair_policy import partition,row
from fit_sequential_short_vote import fit_head,observe
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare
import portable_voc

PRICES=(0.,.125,.25,.5,1.,2.,4.,8.)


def dataset(root):
    src,_=prepare(root);repair_dir=root/"first-short-repair-development";audit=read(repair_dir/"AUDIT.json")
    panels={}
    for panel,batches in src.items():
        group=panels.setdefault("ARC" if panel.startswith("ARC") else panel,[])
        for f,entries in batches.items():
            saved=checked_batch(repair_dir/panel/f,audit["receipts"][panel][f])
            for (q,d,c),receipt in zip(entries,saved["rows"],strict=True):
                a=receipt["repair"]
                assert (q["id"],c["seed"])==(receipt["id"],receipt["seed"])
                r=row(q,panel,d,a,c);r["post_x"]=None;r["post_v"]=None
                if a:
                    alias=dict(a,draft_ids=a["ids"],prompt_tokens=a["prompt_len"])
                    second=observe(q["question"],alias);first=r["x"]
                    r["disagree"]=d["value"]!=a["value"]
                    r["post_x"]=np.r_[first,second,r["disagree"],first[1]-second[1]]
                    paid=r["v"][1].copy()
                    keep=paid.copy();keep[0]=r["v"][0,0]
                    restart=paid+r["control"];restart[0]=r["control"][0]
                    r["post_v"]=np.stack([keep,paid,restart])
                group.append(r)
    return panels


def outputs(model,x):
    return (x-np.asarray(model["mean"]))/model["scale"]@np.asarray(model["coef"]).T+model["intercept"]


def terminal_fit(rows,price):
    able=[r for r in rows if r["allowed"]]
    return fit_head(np.stack([r["post_x"] for r in able]),np.stack([r["post_v"] for r in able]),price)


def terminal_choices(head,rows):
    able=[r for r in rows if r["allowed"]]
    if not able:return {}
    scores=outputs(head,np.stack([r["post_x"] for r in able]))
    scores[[not r["disagree"] for r in able],1]=-np.inf
    return {(r["id"],r["seed"]):int(a) for r,a in zip(able,scores.argmax(axis=1),strict=True)}


def fit(rows,price):
    blocks=partition(rows,3,"post-choice")
    realized={}
    for f in range(3):
        train=[r for r,k in zip(rows,blocks) if k!=f];held=[r for r,k in zip(rows,blocks) if k==f]
        realized.update(terminal_choices(terminal_fit(train,price),held))
    goals=[]
    for r in rows:
        future=r["post_v"][realized[r["id"],r["seed"]]] if r["allowed"] else r["v"][0]
        goals.append([r["v"][0],future,r["v"][2]])
    return dict(price=price,first=fit_head(np.stack([r["x"] for r in rows]),np.stack(goals),price),
                after=terminal_fit(rows,price))


def assess(model,rows):
    first=outputs(model["first"],np.stack([r["x"] for r in rows]))
    first[[not r["allowed"] for r in rows],1]=-np.inf
    pick=first.argmax(axis=1)
    post=terminal_choices(model["after"],[r for r,a in zip(rows,pick,strict=True) if a==1])
    result={};ledger={}
    for r,a in zip(rows,pick,strict=True):
        k=r["id"],r["seed"];terminal=post.get(k)
        observed=r["post_v"][terminal] if a==1 else r["v"][a]
        h,g,t=map(int,observed);ch,cg,ct=map(int,r["control"])
        s=result.setdefault(r["panel"]+"/"+str(k[1]),Counter())
        s.update(n=1,correct=h,generated=g,total=t,control_correct=ch,control_gen=cg,control_total=ct,
                 first=int(a==0),repair=int(a==1),immediate_restart=int(a==2),
                 deferred_restart=int(terminal==2),keep_after_disagreement=int(terminal==0 and r.get("disagree",False)),
                 adopt_after_disagreement=int(terminal==1),fixes=int(h>ch),losses=int(h<ch))
        ledger[k[0]+"/"+str(k[1])]=[int(a),terminal]
    return result,ledger


def run(root):
    panels=dataset(root);results={}
    for held,rows in panels.items():
        other=[v for k,v in panels.items() if k!=held]
        allrows=other[0]+other[1];assert {r["id"] for r in allrows}.isdisjoint(r["id"] for r in rows)
        trials=[]
        for p in PRICES:
            groups=[assess(fit(other[1-i],p),v)[0] for i,v in enumerate(other)]
            stats=[s for group in groups for s in group.values()]
            rank=[-max(max(0.,2*s["generated"]/s["control_gen"]-1) for s in stats),
                  min((s["correct"]-s["control_correct"])/s["n"] for s in stats),
                  sum(s["correct"] for s in stats),-sum(s["total"] for s in stats)]
            trials.append(dict(price=p,rank=rank))
        best=max(trials,key=lambda t:t["rank"])
        model=fit(allrows,best["price"]);summary,cases=assess(model,rows)
        results[held]=dict(calibration=best,trials=trials,by_panel=summary,model=model,choices=cases)
        print(held,[(s,v["correct"],v["generated"],v["repair"],v["adopt_after_disagreement"],v["deferred_restart"]) for s,v in summary.items()])
    out=root/"first-short-repair-development"
    atomic(out/"ADOPTION_TRANSFER.json",dict(independent=False,by_target=results,source=portable_voc.hash_file(out/"AUDIT.json"),
        sha=portable_voc.hash_file(Path(__file__)),scope="Two decision points. Buy repair, accept first, or restart from paid first-draft features. Only after paying for repair choose original answer, repaired answer, or pay a further Original70 call. The buy-repair training target uses grouped out-of-fold choices at the later state. Entire old MMLU32, fresh MMLU32, or ARC30 held out; other groups calibrate price. Measured arm costs recombined, not an end-to-end run."))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
