"""Separate same-draft sampling noise from question-level generalization of repair value."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

from fit_phase2_repair_policy import partition, decide
from fit_short_repair_value import data, fit, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc

SEEDS=(103303,103307)


def native_labels(prior,a):
    target={};replicates={}
    for row in prior:
        key=row["id"],row["seed"]
        r=a[key];value=np.asarray(r["repair"],dtype=float)
        first=np.asarray(r["first"])
        assert first[0]==row["v"][0,0] and row["allowed"]==r["eligible"]
        value[:,2]+=value[:,1]+first[1]+first[2]
        value[:,1]+=first[1]
        assert np.array_equal(value[0],row["v"][1])
        target[key]=row;replicates[key]=value
    return target,replicates


def replacement(row,weighted):
    values=row["v"].astype(float).copy()
    values[1]=weighted
    return dict(row,v=values)


def descriptive(records):
    by_panel={}
    for panel in ("ARC-Challenge","ARC-Easy","pooled"):
        rows=[r for r in records if panel=="pooled" or r["panel"]==panel]
        report={}
        for seed in SEEDS:
            group=[r for r in rows if r["seed"]==seed and r["eligible"]]
            hits=np.array([[v[0] for v in r["repair"]] for r in group])
            costs=np.array([[v[1] for v in r["repair"]] for r in group])
            first=np.array([r["first"][0] for r in group])
            diff=hits-first[:,None]
            report[str(seed)]=dict(eligible=len(group),mixed=int(((hits.min(axis=1)==0)&(hits.max(axis=1)==1)).sum()),
                correct_hist_0_to_4=np.bincount(hits.sum(axis=1),minlength=5).tolist(),
                original_draw_correct=int(hits[:,0].sum()),mean_correct=float(hits.sum(axis=0).mean()),
                first_correct=int(first.sum()),mean_gain=float(diff.sum(axis=0).mean()),
                mean_within_state_accuracy_se=float(np.mean(diff.std(axis=1,ddof=1)/2)),
                mean_within_state_added_gen_se=float(np.mean(costs.std(axis=1,ddof=1)/2)))
        paired={}
        for r in rows:paired.setdefault(r["id"],{})[r["seed"]]=r
        transfer={}
        for arm in ("repair","original"):
            gains=[]
            for pair in paired.values():
                g=[]
                for s in SEEDS:
                    r=pair[s]
                    corr=np.mean([v[0] for v in r["repair"]]) if arm=="repair" else r["original"][0]
                    g.append(corr-r["first"][0])
                gains.append(g)
            x,y=np.array(gains).T
            rho=float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None
            transfer[arm]=dict(questions=len(gains),positive_counts=[int((x>0).sum()),int((y>0).sum())],
                  positive_both=int(((x>0)&(y>0)).sum()),positive_either=int(((x>0)|(y>0)).sum()),
                  opposite_sign=int((x*y<0).sum()),spearman=rho)
        by_panel[panel]=dict(within_fixed_draft=report,cross_parent_seed=transfer)
    return by_panel


def compare(root,records):
    prior=data(root);arc=prior["ARC"]
    lookup={(r["id"],r["seed"]):r for r in records}
    original,draws=native_labels(arc,lookup)
    folds=partition(arc,5,"repair-repeat-v1")
    ref=read(root/"first-short-repair-development/PAIRED_VALUE_TRANSFER.json")
    price=ref["held_source"]["ARC"]["price"]
    assert price==.5
    configurations={};choices={}
    for count in (1,3):
        scores=defaultdict(Counter);seen=set()
        for j in range(4):
            # Rotate the single training draw along with the held continuation.
            labels=[(j+1)%4] if count==1 else [i for i in range(4) if i!=j]
            for f in sorted(set(folds)):
                train=[r for r,k in zip(arc,folds,strict=True) if k!=f]
                held=[r for r,k in zip(arc,folds,strict=True) if k==f]
                background=prior["old"]+prior["fresh"]
                assert {r["id"] for r in train+background}.isdisjoint(r["id"] for r in held)
                rows=[replacement(r,draws[r["id"],r["seed"]][labels].mean(axis=0)) for r in train]
                model=fit(background+rows);pred=predict(held,model);actions,forecast=decide(held,pred,price)
                for r,act,gpred in zip(held,actions,forecast,strict=True):
                    key=r["id"],r["seed"];seen.add((key,j))
                    realized=draws[key][j] if act==1 else r["v"][act]
                    h,g,t=map(int,realized);ch,cg,ct=map(int,r["control"])
                    s=scores[r["panel"]+"/"+str(key[1])]
                    s.update(n=1,h=h,g=g,t=t,c=ch,cg=cg,ct=ct,first=int(act==0),repair=int(act==1),restart=int(act==2),abs_gen_error=abs(gpred-g))
                    choices[count,*key,j]=(int(act),h,g,t)
        assert len(seen)==len(arc)*4
        configurations[str(count)]={k:{**{x+"_per_realization":v/4 for x,v in s.items() if x!="abs_gen_error"},
                                             "cost_forecast_wape_pct":100*s["abs_gen_error"]/s["g"]} for k,s in scores.items()}
    differences={}
    for s in SEEDS:
        ids=sorted(k for k,seed in original if seed==s)
        switched=0;dh=[]
        for q in ids:
            d=[]
            for j in range(4):
                a,h,*_=choices[1,q,s,j];b,hh,*_=choices[3,q,s,j]
                switched+=int(a!=b);d.append(hh-h)
            dh.append(np.mean(d))
        rng=np.random.default_rng(s);d=np.array(dh)
        boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)*100
        differences[str(s)]=dict(n_questions=len(ids),changed_action_per_realization=switched/4,
            delta_correct_per_realization=sum(dh),delta_pp=100*d.mean(),paired_question_bootstrap_95_pp=np.quantile(boot,[.025,.975]).tolist())
    return dict(price=price,train_label_counts=configurations,three_minus_one=differences)


def run(root):
    folder=root/"same-draft-repair-repeats-development";src=folder/"AUDIT.json";audit=read(src)
    for name,hashes in audit["receipts"].items():
        for j,h in enumerate(hashes,1):assert portable_voc.hash_file(folder/(name[:-5]+f"-r{j}.json"))==h
    signal=descriptive(audit["states"]);comparison=compare(root,audit["states"])
    atomic(folder/"SIGNAL_AND_TRANSFER.json",dict(independent=False,source=portable_voc.hash_file(src),runner=portable_voc.hash_file(Path(__file__)),
          by_panel=signal,comparison=comparison,
          scope="Only the repair continuation varies within a fixed first draft. Parent seeds change the observed draft and baseline path. Train on 64 older MMLU questions plus question-held-in ARC training folds. Compare one vs three continuation labels with identical features, background, heads, parent seeds, folds and fixed prior MMLU price. Rotate held repair ordinal and hold out entire evaluation questions. Per-realization means average four observed outcomes, do not multiply question count. Full costs replay one chosen action, not the extra training draws. Intervals resample questions conditional on fitted policies."))
    print(signal["pooled"],comparison["three_minus_one"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
