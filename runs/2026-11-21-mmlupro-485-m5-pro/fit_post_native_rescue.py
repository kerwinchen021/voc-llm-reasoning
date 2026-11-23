"""Fit an extra independent short or repair purchase after the completed native policy."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from decompose_continuation_gain import chance,conditionals,gain
from fit_repair_pair_evidence import load_rows
from learn_native_entry_disputes import pair
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def load(root):
    f=root/"short-option-rotation-development"
    train,trials,_=load_rows(root)
    base={(r["id"],r["seed"]):r for r in train+trials[0]}
    arc=f/"live-complete";live=read(arc/"AUDIT.json")
    source=read(f/"MATCHED_NATIVE_TRANSFER.json")
    choices=read(f/"NATIVE_ENTRY_DISPUTES.json")["fusion_alternatives"]["native_override_on_fused"]
    model=read(f/"live-smoke/MODEL.json")
    entries={}
    for rel,h in read(f/"ENTRY_GATE.json")["training_receipts"].items():entries.update(checked_batch(f/rel,h)["rows"])
    bank={}
    for name in PANELS:
        bank.update((q["id"],q) for q in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()))
    def make(key,s,n,ds,chosen,h,g,t,bias):
        old=base[key,s]
        c=pair(dict(ro=n["readout"],draws=ds,length=n["length"]),np.array(bias),"native")
        native=np.array(n["readout"]["scores"])
        x=np.r_[c["x"],np.log1p(n["length"]),chosen==c["entry"],chosen==c["first"],
                chosen==c["fused"],native.max()-native[chosen]]
        v=np.stack([np.array([h,g,t]),old["v"][0].copy(),old["v"][1].copy()])
        v[1:,1:]+=v[0,1:]
        return dict(id=key,seed=s,panel=old["panel"],x=x,v=v,control=old["control"])
    arrays=defaultdict(list)
    # The baseline choices on each MMLU group were generated using only the other group.
    for rel,h in source["receipts"].items():
        if not rel.startswith("source-"):continue
        for n in checked_batch(f/"matched-prefixes"/rel,h)["rows"]:
            k,s=n["id"],n["seed"];panel=base[k,s]["panel"]
            selected,_=choices[panel]["choices"][f"{k}/{s}"]
            q=bank[k];hit=int(grade_answer(r"\boxed{"+options(q["question"])[selected]+"}",q["answer"],q["grader"]).correct)
            ds=entries[k][:2];g=n["gen"]+2;t=g+n["sub"]+sum(d["submitted"] for d in ds)
            arrays[panel].append(make(k,s,n,ds,selected,hit,g,t,model["position_bias"]))
    d=root/"arc-author-train-numeric-development";info=read(d/"AUDIT.json")["panels"]["ARC-Challenge"]
    arc_bank={p["id"]:p for p in map(json.loads,(d/info["file"]).read_text().splitlines())}
    for rel,h in live["receipts"].items():
        for r in checked_batch(f/rel,h)["rows"]:
            k,s=r["id"],r["seed"];n=r["native"]
            # Grade against the registered roster, without giving targets to the policy.
            q=arc_bank[k];hit=int(grade_answer(r"\boxed{"+r["value"]+"}",q["answer"],q["grader"]).correct)
            arrays["ARC"].append(make(k,s,n,r["entry"],r["chosen"],hit,r["gen"],r["total"],model["position_bias"]))
    return arrays


def predict(train,held):
    x=np.stack([r["x"] for r in train]);z=np.stack([r["x"] for r in held])
    h=np.array([r["v"][0,0] for r in train]);initial=chance(x,h,z);pred=[]
    scale=StandardScaler().fit(x)
    for act in (1,2):
        y=np.stack([r["v"][act,:2]-r["v"][0,:2] for r in train])
        fix,spoil=conditionals(x,y,h,z)
        model=Ridge(alpha=20).fit(scale.transform(x),y[:,1]/1024)
        pred.append(np.stack([gain(initial,fix,spoil),np.maximum(0,model.predict(scale.transform(z)))],axis=1))
    return np.stack(pred,axis=1)


def measure(rows,pred,price):
    scores=pred[:,:,0]-price*pred[:,:,1]
    acts=np.column_stack([np.zeros(len(rows)),scores]).argmax(axis=1)
    out=defaultdict(Counter);decisions={}
    for r,a in zip(rows,acts,strict=True):
        h,g,t=map(int,r["v"][a]);ch,cg,ct=map(int,r["control"]);initial=int(r["v"][0,0])
        s=out[f'{r["panel"]}/{r["seed"]}'];s.update(n=1,correct=h,gen=g,total=t,base=initial,
             fixed=int(h>initial),spoiled=int(h<initial),short=int(a==1),repair=int(a==2),
             original=ch,original_gen=cg,original_total=ct)
        decisions[f'{r["id"]}/{r["seed"]}']=int(a)
    return dict(stats=out,choices=decisions)


def rank(scores):
    return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in scores),
            min((s["correct"]-s["original"])/s["n"] for s in scores),sum(s["correct"] for s in scores),-sum(s["total"] for s in scores))


def run(root):
    a=load(root);train=a["old"]+a["fresh"];held=a["ARC"]
    assert len(train)==192 and len(held)==46 and {r["id"] for r in train}.isdisjoint(r["id"] for r in held)
    prices=(0.,.125,.25,.5,1.,2.,4.,8.)
    sf=np.concatenate([predict(a["fresh"],a["old"]),predict(a["old"],a["fresh"])])
    trials={p:measure(train,sf,p)["stats"] for p in prices}
    best=max(prices,key=lambda p:rank(trials[p].values()))
    pred=predict(train,held);out={p:measure(held,pred,p) for p in sorted({best,.5})}
    dest=root/"short-option-rotation-development"/"live-complete"
    atomic(dest/"RESCUE_TRANSFER.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(dest/"VERIFIED.json"),
        mmlu_source=hash_file(dest.parent/"MATCHED_NATIVE_TRANSFER.json"),predictions_source=hash_file(dest.parent/"NATIVE_ENTRY_DISPUTES.json"),
        price_trials=trials,selected_price=best,arc=out,wall_seconds=None,
        scope="After paying for the complete live native policy, choose keep, independent short solver, or independent short solver plus its eligible repair. Conditional fix/spoil and expected added generation costs learned on paired MMLU. Baseline labels for source questions are out-of-source predictions. Source-only price calibration is descriptive because upstream training groups overlap between folds; ARC never enters the fitting data. Development branch replay, full additional costs, no new whole-policy wall time."))
    print(best,[(p,[(s["correct"],s["gen"],s["short"],s["repair"]) for s in v["stats"].values()]) for p,v in out.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
