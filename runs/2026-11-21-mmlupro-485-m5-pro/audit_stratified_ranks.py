"""Hold out complete source forms; test ranking of dual-seed improvements versus token price."""
from pathlib import Path
import sys

import numpy as np
from fit_range_actions import sources
from fit_range_original_pairs import PRICES, ROOT, apply, folds, make, report, train_bank
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from refit_stratified_original import fit, forecast


def use_price(train):
    cv=folds(train,4);pred=np.zeros((len(train),3));a=np.array([r["outcomes"] for r in train])
    w=np.array([r["weight"] for r in train]);orig=np.einsum("q,qsc->sc",w,a[:,:,1]);winner=None
    for j in range(4):
        ix=[i for i,r in enumerate(train) if cv[r["id"]]==j]
        pred[ix]=forecast(fit([r for r in train if cv[r["id"]]!=j],"mean"),[train[i] for i in ix])
    for p in PRICES:
        use=apply(pred,p);c=np.einsum("q,qsc->sc",w,a[np.arange(len(train)),:,use,:])
        excess=max(0.,max(2*c[:,1]/orig[:,1]-1),max(c[:,2]/orig[:,2]-1))
        gain=c[:,0]-orig[:,0];rank=(-excess,min(gain),sum(gain),-sum(c[:,1]))
        if winner is None or rank>winner[0]:winner=rank,p
    return winner[1]


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified"
    old,new=train_bank(root);rows=[dict(r,weight=1.) for r in old+new];bank={r["id"]:r for r in sources(root)}
    for k,z in read(out/"AUDIT.json")["by_id"].items():
        rows.append(dict(make(k,bank[k]["question"],z["outcomes"]),weight=1/z["inclusion"]))
    for r in rows:
        form=bank[r["id"]]["form"];r["group"]="length" if form in ("customary","metric") else form
    results={};details=[];all_actions=[];units=[]
    for group in sorted({r["group"] for r in rows}):
        train=[r for r in rows if r["group"]!=group];test=[r for r in rows if r["group"]==group]
        price=use_price(train);pred=forecast(fit(train,"mean"),test);chosen=apply(pred,price)
        a=np.array([r["outcomes"] for r in test]); gain=a[:,:,1,0]-a[:,:,0,0]
        joint=(gain>0).all(axis=1)
        # Gain-only ordering is defined even if inner training chose the never-buy policy.
        order=np.argsort(-pred[:,0],kind="stable");top=order[:int(np.ceil(len(order)/4))]
        stats=report(test,chosen)
        stats.update(price=price,joint_positive=int(sum(joint)),selected_joint=int(sum(joint & chosen.astype(bool))),
            top_quarter_joint=int(sum(joint[top])),top_quarter_n=len(top),joint_gain_ranks=[int(np.where(order==i)[0][0])+1 for i in np.where(joint)[0]])
        results[group]=stats
        for r,action,d,p in zip(test,chosen,gain,pred,strict=True):
            details.append(dict(id=r["id"],group=group,selected=int(action),seed_gain=d.tolist(),forecast=p.tolist()))
        units.extend(test);all_actions.extend(chosen)
    total=report(units,all_actions)
    atomic(out/"HELD_FORM_RANKS.json",dict(training_only=True,independent=False,source=hash_file(out/"AUDIT.json"),
        runner=hash_file(Path(__file__)),reports=results,pooled_sample=total,rows=details,
        scope="Complete form held out of Q fitting and price selection. Prices chosen by inner grouped four-fold design-weighted source validation. Outer counts are raw observed paired returns. Rank only by predicted accuracy for top-quarter diagnostic. No development labels or held-out 105 questions."))
    print(total,{k:[v["joint_positive"],v["selected_joint"],v["top_quarter_joint"]] for k,v in results.items()})

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
