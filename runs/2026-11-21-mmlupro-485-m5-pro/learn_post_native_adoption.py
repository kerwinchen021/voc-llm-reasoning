"""Separate purchase and adoption of independent short answers after native inference."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from combine_native_rotation_evidence import centered, evidence
from fit_first_state_evidence import features
from fit_phase2_repair_policy import partition
from fit_post_native_rescue import load as base_rows, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def short_draws(root):
    first_dir=root/"first-short-repair-development"
    parent=read(first_dir/"AUDIT.json")
    bank={}
    for group,batches in prepare(root)[0].items():
        for name,batch in batches.items():
            rep=checked_batch(first_dir/group/name,parent["receipts"][group][name])
            for (q,d,c),s in zip(batch,rep["rows"],strict=True):
                assert (q["id"],c["seed"],d["value"])==(s["id"],s["seed"],s["first"])
                bank[q["id"],c["seed"]]=(q,d,s["repair"])
    extra=root/"additional-short-repair-development";audit=read(extra/"AUDIT.json")
    reg=checked_batch(extra/"REGISTRATION.json",audit["registration"])
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        roster=root/name/"cohort.jsonl";assert hash_file(roster)==reg["parents"][panel]["roster"]
        questions={q["id"]:q for q in map(json.loads,roster.read_text().splitlines())}
        for rel,h in audit["receipts"].items():
            if rel.startswith(panel+"/"):
                b=checked_batch(extra/rel,h)
                for k,d,s in zip(b["ids"],b["draws"],b["fixes"]["rows"],strict=True):
                    assert k==d["id"]==s["id"] and d["value"]==s["first"] and (k,s["seed"]) not in bank
                    bank[k,s["seed"]]=(questions[k],d,s["repair"])
    return bank


def dataset(root):
    f=root/"short-option-rotation-development";live=f/"live-complete"
    base=base_rows(root);short=short_draws(root)
    model=read(f/"live-smoke/MODEL.json");bias=np.array(model["position_bias"])
    choices=read(f/"NATIVE_ENTRY_DISPUTES.json")["fusion_alternatives"]["native_override_on_fused"]
    entries={}
    for rel,h in read(f/"ENTRY_GATE.json")["training_receipts"].items():
        entries.update(checked_batch(f/rel,h)["rows"])
    native={}
    for rel,h in read(f/"MATCHED_NATIVE_TRANSFER.json")["receipts"].items():
        if rel.startswith("source-"):
            for r in checked_batch(f/"matched-prefixes"/rel,h)["rows"]:
                native[r["id"],r["seed"]]=r
    for rel,h in read(live/"AUDIT.json")["receipts"].items():
        for r in checked_batch(f/rel,h)["rows"]:
            native[r["id"],r["seed"]]=r["native"]
            entries.setdefault(r["id"],r["entry"])
    for group,rows in base.items():
        for r in rows:
            key=r["id"],r["seed"];q,d,repair=short[key];n=native[key]
            vals=options(q["question"]);base_choice=choices[group]["choices"][f'{key[0]}/{key[1]}'][0]
            bscore=centered(n["readout"]["scores"]);escore=evidence(entries[key[0]][:2],bias)
            hit=lambda i:int(grade_answer(r"\boxed{"+vals[i]+"}",q["answer"],q["grader"]).correct)
            assert hit(base_choice)==r["v"][0,0]
            post=[];different=[]
            for action,draw in enumerate((d,repair or d),1):
                i=vals.index(draw["value"]);j=base_choice
                assert hit(i)==r["v"][action,0]
                ro=draw["readout"]
                literal=features(q["question"],draw["draft"],vals)
                post.append(np.r_[r["x"],bscore[i]-bscore[j],escore[i]-escore[j],
                    int(ro is None),centered(ro["scores"])[i]-centered(ro["scores"])[j] if ro else 0,
                    *(literal[i]-literal[j]),int(action==2 and i==vals.index(d["value"]))])
                different.append(i!=j)
            r.update(post=post,different=different)
    return base


def adoption(train,held):
    result=np.zeros((len(held),2),dtype=bool)
    ids=np.unique([r["id"] for r in train])
    for a in range(2):
        pairs=[r for r in train if r["v"][0,0]!=r["v"][a+1,0]]
        assert all(r["different"][a] for r in pairs)
        x=np.stack([r["post"][a] for r in pairs]);y=np.array([r["v"][a+1,0] for r in pairs])
        z=np.stack([r["post"][a] for r in held]);heads=[]
        for j in range(5):
            w=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True))
            ws=np.array([w[r["id"]]/2 for r in pairs])
            if len(np.unique(y[ws>0]))<2:
                heads.append(np.full(len(held),(ws@y+.5)/(ws.sum()+1)))
                continue
            scaler=StandardScaler().fit(x,sample_weight=ws)
            head=LogisticRegression(C=.1,max_iter=300).fit(scaler.transform(x),y,sample_weight=ws)
            heads.append(head.predict_proba(scaler.transform(z))[:,1])
        result[:,a]=(np.mean(heads,axis=0)>.5)&np.array([r["different"][a] for r in held])
    return result


def adjusted(rows,adopt):
    out=[]
    for r,take in zip(rows,adopt,strict=True):
        v=r["v"].copy()
        v[1:,0]=np.where(take,v[1:,0],v[0,0])
        out.append(dict(r,v=v))
    return out


def train_purchase(train):
    parts=partition(train,4,"native-rescue-retain")
    out=[]
    for f in np.unique(parts):
        src=[r for r,k in zip(train,parts) if k!=f];held=[r for r,k in zip(train,parts) if k==f]
        assert {r["id"] for r in src}.isdisjoint(r["id"] for r in held)
        out+=adjusted(held,adoption(src,held))
    return out


def purchase(train,test):
    pred=predict(train,test)
    u=pred[:,:,0]-.5*pred[:,:,1]
    return np.column_stack([np.zeros(len(test)),u]).argmax(axis=1)


def measure(rows,acts,adopt):
    rep=defaultdict(Counter);ledger={}
    for r,a,decisions in zip(rows,acts,adopt,strict=True):
        base=int(r["v"][0,0]);h,g,t=map(int,r["v"][a])
        take=bool(a and decisions[a-1] and r["different"][a-1])
        if not take:h=base
        s=rep[f'{r["panel"]}/{r["seed"]}'];ch,cg,ct=map(int,r["control"])
        s.update(n=1,correct=h,gen=g,total=t,base=base,fix=int(h>base),loss=int(h<base),
                 short=int(a==1),repair=int(a==2),adopt=int(take),original=ch,original_gen=cg,original_total=ct,
                 possible_fix=int(a>0 and r["v"][a,0]>base),possible_loss=int(a>0 and r["v"][a,0]<base))
        ledger[f'{r["id"]}/{r["seed"]}']=[int(a),take]
    return dict(stats=rep,choices=ledger)


def run(root):
    data=dataset(root);reports={}
    for target in ("old","fresh","ARC"):
        train=[r for p in ("old","fresh") if p!=target for r in data[p]];test=data[target]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
        post=adoption(train,test);orig=purchase(train,test);new=purchase(train_purchase(train),test)
        reports[target]=dict(auto=measure(test,orig,np.ones_like(post)),retain=measure(test,orig,post),
                             two_stage=measure(test,new,post))
    folder=root/"short-option-rotation-development/live-complete"
    old=read(folder/"RESCUE_TRANSFER.json")["arc"]["0.5"]
    for k,s in reports["ARC"]["auto"]["stats"].items():
        assert all(s[x]==old["stats"][k][x] for x in ("correct","gen","total"))
    atomic(folder/"RESCUE_ADOPTION.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(folder/"RESCUE_TRANSFER.json"),
        price=.5,reports=reports,wall_seconds=None,
        scope="After the native policy, compare automatic adoption, the identical purchased actions with learned adoption, and a buy head trained on out-of-question adoption labels. All acquired prompts and samples are billed even on rejection. Only after purchasing a short or repair branch use its output, numeric scores and literal support. Fixed source price. MMLU group-exchange is descriptive because upstream out-of-group base predictions were archived; ARC is development and outside all training."))
    for name,r in reports["ARC"].items():
        print(name,[(s["correct"],s["gen"],s["total"],s["possible_fix"],s["possible_loss"]) for s in r["stats"].values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
