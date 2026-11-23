"""Calibrate a batch budget on source folds for continuing the original stream to Original70."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from allocate_stream_budget import assignments
from collect_sciq_word_reviews import register
from fit_stream_review import fit,predict,review_cost,summary
from fit_stream_second_decision import dataset
from measure_stream_review import ROOT,STUDY
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

FRACTIONS=(.5,.45,.4,.35,.3,.25,0.)


def price(scores,early,prompt,terminal,fraction):
    n=len(early);emit=np.array([a["emit"] for a in early]);kept=np.array([a["kept"] for a in early]);prompt=np.asarray(prompt)
    first=(kept+1)[:,None]+np.column_stack([np.zeros(n),prompt])+np.stack([review_cost(a) for a in early])
    stop=first+emit[:,None]
    prices=np.maximum(first[:,None,:],stop[:,None,:]+scores[:,:,1:]*1024);prices[:,0]=stop
    # Fitted Q predicts the earlier experiment's paid complete restart. Undo the sunk stage,
    # then retain the physically shared first prefix and omit its duplicate original prompt.
    original=np.maximum(1,prices[:,2]-first)
    original[:,0]=np.maximum(original[:,0],kept)
    original[:,1]=np.maximum(original[:,1],original[:,0]+prompt)
    prices[:,2]=original+np.stack([review_cost(a) for a in early])+1
    choices=assignments(n);i=np.arange(n);amounts=prices[i,choices].sum(axis=1)
    caps=original.sum(axis=0)*[fraction,1.]
    valid=(amounts<=caps).all(axis=1)&~((choices==1)&np.asarray(terminal)).any(axis=1)
    if valid.any() and fraction>0:
        utility=np.clip(scores[i,choices,0],-1,1).sum(axis=1)-.1*amounts[:,0]/1024.
        sel=choices[np.argmax(np.where(valid,utility,-np.inf))]
    else:sel=np.zeros(n,int)
    return sel,prices[i,sel],dict(budget=caps.tolist(),forecast_original=original.sum(axis=0).tolist(),feasible=bool(valid.any()))


def actual_reuse(r):
    mat=r["matrix"].copy()
    mat[2]=r["original"]+np.r_[0,review_cost(r["early"])+1]
    return dict(r,matrix=mat)


def train(root):
    study=root/ROOT/STUDY
    protocol=register(study/"REUSE_PROTOCOL.json",dict(runner=hash_file(Path(__file__)),source=hash_file(study/"source/RECEIPTS.json"),
        fractions=list(FRACTIONS),scope="Continue the existing Original70 sampler to its normal native checkpoint, then call its exact frozen router/action implementation. One native prompt. Pay early reviews, sampler lookahead, native downstream requests. Reprice archived full restart trajectories. Calibrate batch budget fraction using grouped out-of-fold source predictions, constrain separately by both seeds and both source panels; no target labels or target baseline costs at decision. Rank feasible fractions by worst source-panel accuracy delta, then total correct, then lower generated. OOF budget-selection diagnostics are exploratory."))
    rows=dataset(root,"source")
    # Hold out whole batches in both seeds so no budget decision mixes source models in a batch.
    groups={};folds=[]
    for r in rows:
        batch=r["batch"].rsplit("-",1)[0]
        groups.setdefault(batch,len(groups)%5)
        folds.append(groups[batch])
    assert all(len({folds[i] for i,r in enumerate(rows) if r["id"]==k})==1 for k in {r["id"] for r in rows})
    folds=np.array(folds);x=np.stack([r["x"] for r in rows]);pred=np.zeros((len(rows),3,3))
    for j in range(5):
        pred[folds==j]=predict(fit([r for r,i in zip(rows,folds,strict=True) if i!=j]),x[folds==j])
    cash=[actual_reuse(r) for r in rows];results=[]
    for frac in FRACTIONS:
        ix=np.zeros(len(rows),int)
        for batch in dict.fromkeys(r["batch"] for r in rows):
            idx=[i for i,r in enumerate(rows) if r["batch"]==batch];rr=[rows[i] for i in idx]
            ix[idx],_,_=price(pred[idx],[r["early"] for r in rr],[r["prompt"] for r in rr],[r["terminal"] for r in rr],frac)
        panels={}
        for p in set(r["panel"] for r in rows):
            ids=[i for i,r in enumerate(rows) if r["panel"]==p]
            panels[p]=summary([cash[i] for i in ids],ix[ids])
        results.append(panels)
    def values(i):
        return [s for v in results[i].values() for s in v.values()]
    eligible=[i for i in range(len(FRACTIONS)) if all(z["savings"][0]>=50 and z["savings"][1]>=0 for z in values(i))]
    assert eligible
    best=max(eligible,key=lambda i:(min(z["delta_pp"] for z in values(i)),sum(z["actual"][0] for z in values(i)),-sum(z["actual"][1] for z in values(i))))
    frozen=read(study/"FROZEN.json")
    register(study/"REUSE_FROZEN.json",dict(source=hash_file(study/"FROZEN.json"),protocol=protocol,
        fraction=FRACTIONS[best],trials=results,selected_cv=results[best],train_ids=frozen["train_ids"]))
    print("fraction",FRACTIONS[best],[(p,[s["actual"] for s in v.values()]) for p,v in results[best].items()])


if __name__=="__main__":train(Path(sys.argv[1]).resolve())
