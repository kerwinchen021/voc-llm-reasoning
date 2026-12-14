"""Train a two-stage policy for a paid cyclic entry readout followed by optional short generation."""
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fit_phase2_repair_policy import partition
from fit_repair_pair_evidence import load_rows
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from probe_rotated_short_options import policy, read_choices
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def acquire(root, train, folder):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    qmodel,plan,_,_,binding = inputs(root,portable_voc.MODEL.parent)
    audit = read(folder/"AUDIT.json")
    parent = checked_batch(folder/"REGISTRATION.json",audit["registration"])
    assert qmodel.sha256==parent["q"] and binding["files"]==parent["model"]
    assert parent["runner"] == hash_file(Path(read_choices.__code__.co_filename))
    bank={}
    for name in PANELS:
        bank.update((q["id"],q) for q in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()))
    binding=dict(runner=hash_file(Path(__file__)),parent=hash_file(folder/"AUDIT.json"),
        ids=sorted({r["id"] for r in train}),model=parent["model"],q=parent["q"],
        design="Measure identical four-order entry readout once per 96 MMLU development questions. Share deterministic readout over seeds and charge separately. Tune price on held-out MMLU groups; evaluate on previously exposed ARC-Challenge. Compare entry confidence gate and entry with post-first gate.")
    reg=folder/"TRAIN_REGISTRATION.json"
    if reg.exists():
        assert read(reg)==binding
    else:
        atomic(reg,binding)
    regsha=hash_file(reg)
    receipts={};reads={};elapsed=0.
    backend=None
    for i in range(0,len(binding["ids"]),8):
        keys=binding["ids"][i:i+8];filename=f"entry-train-{i:03}.json";f=folder/filename
        if not f.exists():
            if backend is None:
                backend,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter()
            batch={k:read_choices(backend,bank[k]["question"],[]) for k in keys}
            atomic(f,dict(registration=regsha,rows=batch,seconds=perf_counter()-start))
        b=read(f);assert b["registration"]==regsha and list(b["rows"])==keys
        receipts[filename]=hash_file(f);reads.update(b["rows"]);elapsed+=b["seconds"]
    held=prepare(root)[0]["ARC-Challenge"]
    for name,h in audit["receipts"].items():
        batch=checked_batch(folder/name,h)
        for (q,_,c),s in zip(held[name],batch["rows"],strict=True):
            k=q["id"];assert k==c["problem_id"]==s["id"]
            observed=s["readouts"]["entry"]
            assert reads.setdefault(k,observed)==observed
            bank[k]=q
    return bank,reads,regsha,receipts,elapsed


def state(r,q,cases):
    i,g,s=policy(cases,4)
    vals=options(q["question"])
    aligned=[]
    for c in cases:
        z=np.zeros(4);z[c["order"]]=c["logits"];aligned.append(z-z.mean())
    aligned=np.array(aligned)
    pooled=aligned.mean(axis=0);rank=np.sort(pooled)
    votes=np.bincount([c["choice"] for c in cases],minlength=4)
    e=np.array([rank[-1]-rank[-2],rank[-1]-rank[0],votes[i]/4, max(votes)/4,
                np.std(aligned[:,i]),np.log1p(len(q["question"])),len(q["question"].split())/50])
    first=vals.index(r["first_value"])
    z=np.r_[e,r["x"],i==first,pooled[i]-pooled[first],votes[first]/4]
    correct=int(grade_answer(r"\boxed{"+vals[i]+"}",q["answer"],q["grader"]).correct)
    bill=np.array([0,g,s+g])
    entry=bill.copy();entry[0]=correct
    short=r["v"][0]+bill
    retain=short.copy();retain[0]=correct
    post=np.stack([short,retain,r["v"][1]+bill,r["v"][2]+bill])
    return dict(id=r["id"],panel=r["panel"],seed=r["seed"],e=e,z=z,entry=entry,
                original=r["control"]+bill,post=post,control=r["control"],allowed=r["allowed"])


def fit_model(rows,feature,values,price):
    x=np.stack([r[feature] for r in rows])
    v=np.stack(values);u=v[:,:,0]-price*v[:,:,1]/1024.
    keys=np.array([r["id"] for r in rows]);uni=np.unique(keys);heads=[]
    for j in range(5):
        counts=Counter(np.random.default_rng(7327+j).choice(uni,len(uni),replace=True))
        w=np.array([counts[k]/2 for k in keys])
        sc=StandardScaler().fit(x,sample_weight=w)
        model=Ridge(alpha=20.).fit(sc.transform(x),u-u[:,:1],sample_weight=w)
        heads.append((sc,model))
    return heads


def choose(heads,rows,feature):
    x=np.stack([r[feature] for r in rows])
    s=np.mean([model.predict(sc.transform(x)) for sc,model in heads],axis=0)
    if feature=="z":
        s[[not r["allowed"] for r in rows],2]=-np.inf
    return s.argmax(axis=1)


def fit_route(rows,price):
    folds=partition(rows,4,"entry-rotations-buy-short")
    paid={}
    for j in np.unique(folds):
        train=[r for r,k in zip(rows,folds) if k!=j];held=[r for r,k in zip(rows,folds) if k==j]
        assert {r["id"] for r in held}.isdisjoint(r["id"] for r in train)
        head=fit_model(train,"z",[r["post"] for r in train],price)
        for r,a in zip(held,choose(head,held,"z"),strict=True):
            paid[r["id"],r["seed"]]=r["post"][a]
    source=[np.stack([r["entry"],r["original"],paid[r["id"],r["seed"]]]) for r in rows]
    return (fit_model(rows,"e",source,price),fit_model(rows,"z",[r["post"] for r in rows],price))


def evaluate(models,rows):
    a=choose(models[0],rows,"e");b=choose(models[1],rows,"z")
    totals=defaultdict(Counter);choices={}
    for r,i,j in zip(rows,a,b,strict=True):
        value=[r["entry"],r["original"],r["post"][j]][i]
        h,g,t=map(int,value);ch,cg,ct=map(int,r["control"])
        totals[f'{r["panel"]}/{r["seed"]}'].update(n=1,correct=h,gen=g,total=t,
            original_correct=ch,original_gen=cg,original_total=ct,entry=int(i==0),direct_original=int(i==1),
            buy_short=int(i==2),short=int(i==2 and j==0),return_entry=int(i==2 and j==1),
            repair=int(i==2 and j==2),restart=int(i==2 and j==3))
        choices[f'{r["id"]}/{r["seed"]}']=[int(i),int(j) if i==2 else None]
    return dict(stats=totals,choices=choices)


def rank(stats):
    return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in stats),
            min((s["correct"]-s["original_correct"])/s["n"] for s in stats),
            sum(s["correct"] for s in stats),-sum(s["total"] for s in stats))


def run(root):
    folder=root/"short-option-rotation-development";train,trials,_=load_rows(root)
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bank,reads,reg,receipts,seconds=acquire(root,train,folder)
    convert=lambda rs:[state(r,bank[r["id"]],reads[r["id"]]) for r in rs]
    train=convert(train);held=convert([r for r in trials[0] if r["panel"]=="ARC-Challenge"])
    prices=(0.,.125,.25,.5,1.,2.,4.)
    tuning={};result={}
    for p in prices:
        scores={}
        for name in ("old","fresh"):
            src=[r for r in train if r["panel"]!=name];val=[r for r in train if r["panel"]==name]
            scores.update(evaluate(fit_route(src,p),val)["stats"])
        tuning[p]=scores
    best=max(prices,key=lambda p:rank(tuning[p].values()))
    for p in sorted({best,.5}):
        result[p]=evaluate(fit_route(train,p),held)
    atomic(folder/"ENTRY_GATE.json",dict(independent=False,registration=reg,training_receipts=receipts,
        training_probe_seconds=seconds,price_tuning=tuning,selected=best,transfer=result,
        wall_seconds=None,scope="Every route pays the four entry prompts and decoded tokens. The choice to buy short uses only entry evidence. After short, features may use agreement with entry and first-draft evidence. Full charges retained on returning to an earlier answer or restarting. Nested question-level cross-fit for buy-short target and whole-group price selection on MMLU. This is an ARC development policy replay."))
    print(best,[(p,[(k,s["correct"],s["gen"],s["total"]) for k,s in v["stats"].items()]) for p,v in result.items()])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
