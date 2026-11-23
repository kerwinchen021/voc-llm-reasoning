"""Match count and realized complete costs when auditing held-form ranking decisions."""
from pathlib import Path
import sys

import numpy as np
from fit_range_actions import sources
from fit_range_original_pairs import ROOT,make,train_bank
from fit_science_entry_q import features
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from rank_paired_long_gain import select


def run(root):
    out=root/ROOT/"range-training-mixed/original-pairs/stratified"
    frozen=read(out/"PAIRED_RANK_FROZEN.json");bank={r["id"]:r for r in sources(root)}
    a,b=train_bank(root);rows=[dict(r,weight=1.) for r in a+b]
    for k,z in read(out/"AUDIT.json")["by_id"].items():
        rows.append(dict(make(k,bank[k]["question"],z["outcomes"]),weight=1/z["inclusion"]))
    for r in rows:
        f=bank[r["id"]]["form"];r["group"]="length" if f in ("metric","customary") else f
    A=np.array([r["outcomes"] for r in rows]);base=A[:,:,0].sum(axis=0);delta=A[:,:,1]-A[:,:,0]
    chosen=np.array([frozen["decisions"]["paired"][r["id"]] for r in rows])
    target=base+np.einsum("q,qsc->sc",chosen,delta)
    assert target.tolist()==frozen["held_source"]["paired"]["candidate"]
    rng=np.random.default_rng(103313);n_samples=60000;totals=np.broadcast_to(base,(n_samples,2,3)).copy()
    anchor=np.zeros(len(rows),int);counts={}
    for group in sorted({r["group"] for r in rows}):
        ids=np.array([i for i,r in enumerate(rows) if r["group"]==group]);k=int(chosen[ids].sum())
        counts[group]=[len(ids),k]
        if not k:continue
        alt=select([r for r in rows if r["group"]!=group],False)["model"]
        x=np.stack([features(rows[i]["question"])[1] for i in ids]);z=np.clip((x-alt["mean"])/alt["scale"],-4,4)
        scores=np.column_stack([np.ones(len(ids)),z])@np.mean(alt["heads"],axis=0)
        anchor[ids[np.argsort(-scores,kind="stable")[:k]]]=1
        perms=np.argsort(rng.random((n_samples,len(ids))),axis=1)[:,:k]
        totals+=delta[ids[perms]].sum(axis=1)
    at=base+np.einsum("q,qsc->sc",anchor,delta)
    good=np.all(abs(totals[:,:,1:]/target[None,:,1:]-1)<=.025,axis=(1,2))
    assert good.sum()>0
    hits=totals[good,:,0]
    report=dict(training_only=True,independent=False,source=hash_file(out/"PAIRED_RANK_FROZEN.json"),runner=hash_file(Path(__file__)),
        seed=103313,trials=n_samples,eligible=int(good.sum()),counts=counts,target=target.tolist(),anchor_same_count=at.tolist(),
        random_hits_mean=hits.mean(axis=0).tolist(),random_hits_quantiles=np.quantile(hits,[.025,.5,.975],axis=0).tolist(),
        random_at_least_paired_both=float(np.mean(np.all(hits>=target[:,0],axis=1))),
        scope="47 observed source questions, outer held-form predictions. Preserve number of long purchases in each held form. Keep random draws within 2.5% of observed total and generated token costs in each seed. Offline realized-cost matching. Quantiles describe random routes, not independent-test confidence intervals.")
    atomic(out/"RANK_MATCHED_COST.json",report);print(report)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
