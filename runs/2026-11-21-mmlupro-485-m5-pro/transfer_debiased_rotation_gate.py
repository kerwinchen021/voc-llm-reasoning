"""Test a cheaper entry gate with training-only correction for letter position."""
from pathlib import Path
import sys

import numpy as np

from calibrate_short_option_positions import score
from fit_repair_pair_evidence import load_rows
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from portable_voc import hash_file
from train_rotated_entry_gate import acquire, evaluate, fit_route, rank
from voc_baseline.grading import grade_answer


def offsets(rows, bank):
    ids=sorted({r["id"] for r in rows})
    x=np.array([[d["logits"] for d in bank[k]] for k in ids])
    assert x.shape==(len(ids),4,4)
    return (x-x.mean(axis=2,keepdims=True)).mean(axis=(0,1))


def convert(rows,bank,questions,bias,count):
    out=[]
    for r in rows:
        k=r["id"];q=questions[k];draws=bank[k]
        opt,g,sub=score(draws,bias,count)
        logits=[];selected=[]
        for d in draws[:count]:
            x=np.array(d["logits"])-bias;x-=x.mean()
            aligned=np.zeros(4);aligned[d["order"]]=x;logits.append(aligned)
            selected.append(aligned.argmax())
        v=np.mean(logits,axis=0)
        assert opt==v.argmax()
        ranked=np.sort(v);votes=np.bincount(selected,minlength=4)/count
        vals=options(q["question"]);i=vals.index(r["first_value"])
        e=np.array([ranked[-1]-ranked[-2],ranked[-1]-ranked[0],votes[opt],max(votes),
                    np.std(np.array(logits)[:,opt]),np.log1p(len(q["question"])),len(q["question"].split())/50])
        z=np.r_[e,r["x"],i==opt,v[opt]-v[i],votes[i]]
        bill=np.array([0,g,sub+g]);first=r["v"][0]+bill
        entry=bill.copy();entry[0]=int(grade_answer(r"\boxed{"+vals[opt]+"}",q["answer"],q["grader"]).correct)
        keep=first.copy();keep[0]=entry[0]
        out.append(dict(id=k,panel=r["panel"],seed=r["seed"],control=r["control"],allowed=r["allowed"],
                e=e,z=z,entry=entry,original=r["control"]+bill,post=np.stack([first,keep,r["v"][1]+bill,r["v"][2]+bill])))
    return out


def run(root):
    folder=root/"short-option-rotation-development"
    train,trials,_=load_rows(root)
    questions,bank,_,_,_=acquire(root,train,folder)
    test=[r for r in trials[0] if r["panel"]=="ARC-Challenge"]
    prices=(0.,.125,.25,.5,1.,2.,4.)
    result={}
    for count in (1,2):
        tuning={p:{} for p in prices}
        for name in ("old","fresh"):
            src=[r for r in train if r["panel"]!=name];val=[r for r in train if r["panel"]==name]
            source_bias=offsets(src,bank)
            x=convert(src,bank,questions,source_bias,count);z=convert(val,bank,questions,source_bias,count)
            for p in prices:
                tuning[p].update(evaluate(fit_route(x,p),z)["stats"])
        best=max(prices,key=lambda p:rank(tuning[p].values()))
        b=offsets(train,bank);x=convert(train,bank,questions,b,count);z=convert(test,bank,questions,b,count)
        results={p:evaluate(fit_route(x,p),z) for p in sorted({.5,best})}
        result[str(count)]=dict(selected_price=best,tuning=tuning,test=results)
        print(count,best,[(p,[(s['correct'],s['gen'],s['total']) for s in t["stats"].values()]) for p,t in results.items()])
    atomic(folder/"DEBIASED_GATE.json",dict(independent=False,source=hash_file(folder/"ENTRY_GATE.json"),
        offset_audit=hash_file(folder/"LABEL_POSITION_AUDIT.json"),runner=hash_file(Path(__file__)),results=result,
        wall_seconds=None,scope="The same five-head causal route as the full rotation experiment, using 1 or 2 charged entry calls. Estimate positional offsets only on training questions for each MMLU validation group; ARC uses all MMLU calibration. Prices selected in source groups independently per call count. Both are later exploratory probes after seeing the ARC rotation diagnostics."))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
