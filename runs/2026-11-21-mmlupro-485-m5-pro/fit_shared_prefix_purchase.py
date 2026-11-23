"""Evaluate advance/finish at the native stopping signal, observing only billed prefix tokens."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from audit_option_trajectory import events, parsed
from collect_sciq_word_reviews import register
from fit_range_original_pairs import PRICES, ROOT, SEEDS, apply, folds, terminal, train_bank
from fit_science_entry_q import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL, hash_file
from run_resume16_transfer import panels
from voc_baseline.grading import grade_answer


def token_features(tok,short,original):
    st=short["initial"]
    ids=list(st["reasoning"]);forced=short["forced"]
    if forced:ids[-1]=short["ordinary"]
    prompt=st["question"];vs=[parsed(v) for v in options(prompt)]
    text=tok.decode(ids,skip_special_tokens=True)
    es=events(text,vs,False);counts=Counter(e[0] for e in es);freq=sorted(counts.values(),reverse=True)+[0,0]
    last=text[-160:].lower()
    x=np.r_[features(prompt)[1],np.log1p(len(ids)),forced,np.log1p(len(st["prompt"])),
        len(es),len(counts),freq[0],freq[1],sum(e[2] or e[3] for e in es),sum(e[1]>=len(text)-120 for e in es),
        *(int(h in last) for h in ("so","answer","wait","but","therefore","maybe","=","?"))]
    other=original["original_state"]
    assert st["prompt"]==other["prompt"]
    match=other["reasoning"][:len(ids)]==ids
    return x,match,len(ids)


def collect(root,role):
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    folder=root/ROOT;word=folder/"sciq/word-numbers";dest=folder/"range-training-mixed/original-pairs"
    rows=[]
    def add(q,seed,group,s,c,rewards):
        x,match,n=token_features(tok,s,c)
        rows.append(dict(id=q["id"],seed=seed,panel=group,x=x,matched=match,n=n,outcomes=np.asarray(rewards)))
    if role=="source":
        old,new=train_bank(root);bank={r["id"]:r for r in old+new}
        early=word.parent;au=read(early/"paired/AUDIT.json")
        for name,digest in au["receipts"].items():
            if not name.startswith("pilot/"):continue
            a=checked_batch(early/name,digest)["arms"]
            for c in a["original"]["rows"]:
                k=c["problem_id"];s=c["seed"];n=a["early"]["rows"][k]["native"]
                z=dict(initial=n["state"],forced=n["forced"],ordinary=n["ordinary_token"])
                add(dict(id=k),s,"pilot",z,c,bank[k]["outcomes"][SEEDS.index(s)])
        audit=read(dest/"AUDIT.json")
        for name,digest in audit["receipts"].items():
            arms=checked_batch(dest/name,digest)["arms"]
            for c,z in zip(arms["original"]["rows"],arms["fixed16"]["rows"],strict=True):
                k=z["id"];s=z["seed"];assert k==c["problem_id"]
                add(dict(id=k),s,audit["states"][k]["group"],z,c,bank[k]["outcomes"][SEEDS.index(s)])
    else:
        short=word/"resume16-live";hashes=read(short/"AUDIT.json")["receipts"]
        for name,(panel,qs,cs,_,_) in panels(root,word).items():
            raw=checked_batch(short/name,hashes[name])
            for q,c,z in zip(qs,cs,raw["rows"],strict=True):
                assert q["id"]==c["problem_id"]==z["id"]
                hit=int(grade_answer(z["text"],q["answer"],q["grader"]).correct)
                add(q,z["seed"],panel,z,c,[[hit,z["gen"],z["total"]],terminal(q,c)])
    return rows


def fit(rows):
    ids=sorted({r["id"] for r in rows});idx=[ids.index(r["id"]) for r in rows]
    x=np.stack([r["x"] for r in rows]);scale=StandardScaler().fit(x);x=np.clip(scale.transform(x),-4,4)
    y=np.stack([r["outcomes"][1]-r["outcomes"][0] for r in rows]).astype(float);y[:,1:]/=1024
    heads=[];bias=[]
    for j in range(5):
        ct=np.bincount(np.random.default_rng(7001+j).integers(len(ids),size=len(ids)),minlength=len(ids))
        m=Ridge(alpha=20).fit(x,y,sample_weight=ct[idx]/2)
        heads.append(m.coef_.tolist());bias.append(m.intercept_.tolist())
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads,bias=bias)


def pred(m,rows):
    x=np.clip((np.stack([r["x"] for r in rows])-m["mean"])/m["scale"],-4,4)
    return x@np.mean(m["heads"],axis=0).T + np.mean(m["bias"],axis=0)


def summary(rows,actions):
    stats={}
    for r,use in zip(rows,actions,strict=True):
        s=stats.setdefault(str(r["seed"]),Counter())
        f,o=r["outcomes"];v=r["outcomes"][use]
        s.update(n=1,linear_prefix_match=int(r["matched"]),original_selected=int(use),unmatched_original_selected=int(use and not r["matched"]),
                 correct=int(v[0]),gen=int(v[1]),total=int(v[2]),fixed_hits=int(f[0]),orig_hits=int(o[0]),orig_gen=int(o[1]),orig_total=int(o[2]))
    return stats


def run(root,role):
    out=root/ROOT/"range-training-mixed/original-pairs";rows=collect(root,role)
    if role=="source":
        cv=folds(rows,4);p=np.zeros((len(rows),3))
        for k in range(4):
            ix=[i for i,r in enumerate(rows) if cv[r["id"]]==k]
            p[ix]=pred(fit([r for r in rows if cv[r["id"]]!=k]),[rows[i] for i in ix])
        grid=[]
        for price in PRICES:
            s=summary(rows,apply(p,price))
            excess=max(max(0,2*v["gen"]/v["orig_gen"]-1,v["total"]/v["orig_total"]-1) for v in s.values())
            gain=[v["correct"]-v["orig_hits"] for v in s.values()]
            grid.append(dict(price=price,summary=s,rank=[-float(excess),min(gain),sum(gain),-sum(v["gen"] for v in s.values())]))
        winner=max(grid,key=lambda z:z["rank"])
        register(out/"PREFIX_FROZEN.json",dict(runner=hash_file(Path(__file__)),source=hash_file(out/"AUDIT.json"),
            selected=winner,grid=grid,model=fit(rows),folds=cv,
            scope="Only the question and emitted native prefix through the first natural or forced exit signal, before the extra 16 tokens and all numeric and letter readouts. The ordinary token is available at the forced gate. Never use agreement with the archived Original70 prefix for decisions. Single cost price for fitting selection and deployment. Matched-prefix subset reported separately. Full-path replay; actual live re-batching and sampler bookkeeping need independent measurement."))
        print(winner)
        return
    m=read(out/"PREFIX_FROZEN.json");assert m["runner"]==hash_file(Path(__file__))
    assert not any(r["id"] in m["folds"] for r in rows)
    by_panel={};choices=[]
    for panel in sorted({r["panel"] for r in rows}):
        group=[r for r in rows if r["panel"]==panel];p=pred(m["model"],group);use=apply(p,m["selected"]["price"])
        stats=summary(group,use)
        mask=np.array([r["matched"] for r in group])
        by_panel[panel]=dict(all=stats,matched_only=summary([r for r in group if r["matched"]],use[mask]))
        for r,v,forecast in zip(group,use,p,strict=True):
            choices.append(dict(id=r["id"],seed=r["seed"],n=r["n"],matched=r["matched"],action=int(v),forecast=forecast.tolist()))
    atomic(out/"PREFIX_TRANSFER.json",dict(independent=False,frozen=hash_file(out/"PREFIX_FROZEN.json"),reports=by_panel,rows=choices))
    print({k:v["all"] for k,v in by_panel.items()})

if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2])
