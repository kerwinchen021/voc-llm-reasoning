"""Learn whether to use the entry answer on native/entry disagreement."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from combine_native_rotation_evidence import centered,evidence
from fit_matched_native_rotation import bias_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def pair(r,bias,default):
    ds=r["draws"][:2];native=centered(r["ro"]["scores"]);prior=evidence(ds,bias)
    a=native.argmax();b=prior.argmax();f=(native+.25*prior).argmax()
    if default=="fused":
        a=f
    return dict(r,first=int(a),native_choice=int(native.argmax()),entry=int(b),fused=int(f),
        x=np.array([native[a]-native[b],prior[b]-prior[a],np.sort(prior)[-1]-np.sort(prior)[-2],
                    np.sort(native)[-1]-np.sort(native)[-2],np.clip(r["ro"]["margin"],0,10),
                    sum(d["choice"]==b for d in ds)/2,r["length"]/256,1.*(b==f)]))


def learn(train,held):
    selected=[r for r in train if r["first"]!=r["entry"] and r["target"][r["entry"]]!=r["target"][r["first"]]]
    ids=np.unique([r["id"] for r in train])
    x=np.stack([r["x"] for r in selected]);y=np.array([r["target"][r["entry"]] for r in selected])
    z=np.stack([r["x"] for r in held]);predictions=[]
    for j in range(5):
        ct=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True))
        w=np.array([ct[r["id"]]/2 for r in selected])
        if len(set(y[w>0]))<2:
            predictions.append(np.full(len(z),(w@y+.5)/(w.sum()+1)))
            continue
        scale=StandardScaler().fit(x,sample_weight=w)
        m=LogisticRegression(C=.1,max_iter=300).fit(scale.transform(x),y,sample_weight=w)
        predictions.append(m.predict_proba(scale.transform(z))[:,1])
    return np.mean(predictions,axis=0),len(selected)


def evaluate(train,held,default="native",retain="native"):
    bias=bias_for(train)
    source=[pair(r,bias,default) for r in train];test=[pair(r,bias,default) for r in held]
    assert {r["id"] for r in source}.isdisjoint(r["id"] for r in test)
    probs,informative=learn(source,test);stats=defaultdict(Counter);ledger={}
    for p,r in zip(probs,test,strict=True):
        adopt=r["entry"]!=r["first"] and p>.5
        fallback=r["fused"] if retain=="fused" else r["first"]
        chosen=r["entry"] if adopt else fallback;hit=int(r["target"][chosen])
        ref=int(r["target"][r["native_choice"]]);g=r["gen"]+2;t=r["gen"]+r["sub"]+sum(d["submitted"]+1 for d in r["draws"][:2])
        s=stats[f'{r["panel"]}/{r["seed"]}']
        s.update(n=1,correct=hit,gen=g,total=t,native=ref,disagree=int(r["entry"]!=r["first"]),
                 switched=int(chosen!=r["native_choice"]),fix=int(hit>ref),spoil=int(hit<ref))
        ledger[f'{r["id"]}/{r["seed"]}']=[int(chosen),float(p)]
    return dict(stats=stats,choices=ledger,informative_training_states=informative)


def run(root):
    f=root/"short-option-rotation-development";m=read(f/"MATCHED_NATIVE_TRANSFER.json")
    e=read(f/"ENTRY_GATE.json");entries={}
    for n,h in e["training_receipts"].items():entries.update(checked_batch(f/n,h)["rows"])
    bank={}
    for label,name in zip(("old","fresh"),PANELS,strict=True):
        for p in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()):bank[p["id"]]=p,label
    d=root/"arc-author-train-numeric-development";panel=read(d/"AUDIT.json")["panels"]["ARC-Challenge"]
    assert hash_file(d/panel["file"])==panel["roster_sha256"]
    for p in map(json.loads,(d/panel["file"]).read_text().splitlines()):bank[p["id"]]=p,"ARC-Challenge"
    def make(r,draws):
        p,group=bank[r["id"]]
        targets=[int(grade_answer(r"\boxed{"+v+"}",p["answer"],p["grader"]).correct) for v in options(p["question"])]
        return dict(id=r["id"],seed=r["seed"],panel=group,ro=r["readout"],length=r["length"],draws=draws,
                    target=targets,gen=r["gen"],sub=r["sub"])
    train=[]
    for n,h in m["receipts"].items():
        if n.startswith("source-"):
            train.extend(make(r,entries[r["id"]]) for r in checked_batch(f/"matched-prefixes"/n,h)["rows"])
    nd=root/"native-thinking-end-development";a=read(nd/"AUDIT.json");test=[]
    for n,h in read(f/"AUDIT.json")["receipts"].items():
        b=checked_batch(f/n,h);nb=checked_batch(nd/"batches"/n,a["receipts"][n])
        for r,s in zip(nb["rows"],b["rows"],strict=True):
            assert (r["id"],r["seed"])==(s["id"],s["seed"])
            test.append(make(r,s["readouts"]["entry"]))
    out={name:evaluate([r for r in train if r["panel"]!=name],[r for r in train if r["panel"]==name]) for name in ("old","fresh")}
    out["ARC"]=evaluate(train,test)
    alternatives={}
    for key,default,retain in (("fused_default","fused","fused"),("native_override_on_fused","native","fused")):
        alternatives[key]={name:evaluate([r for r in train if r["panel"]!=name],[r for r in train if r["panel"]==name],default,retain)
                           for name in ("old","fresh")}
        alternatives[key]["ARC"]=evaluate(train,test,default,retain)
    atomic(f/"NATIVE_ENTRY_DISPUTES.json",dict(independent=False,source=hash_file(f/"MATCHED_NATIVE_TRANSFER.json"),
        entry=hash_file(f/"ENTRY_GATE.json"),runner=hash_file(Path(__file__)),by_target=out,fusion_alternatives=alternatives,wall_seconds=None,
        scope="Two paid entry placements plus complete native early-stop and numeric readout. On disagreement, estimate whether entry rather than native is right using only observed scores, votes and length. Fit regularized five-head paired preference on informative MMLU training disagreements. Position bias learned only on training groups. Fixed probability threshold 0.5. ARC development previously inspected; original physical ARC prefixes."))
    print({k:[s["correct"] for s in v["ARC"]["stats"].values()] for k,v in dict(native=out,**alternatives).items()})


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
