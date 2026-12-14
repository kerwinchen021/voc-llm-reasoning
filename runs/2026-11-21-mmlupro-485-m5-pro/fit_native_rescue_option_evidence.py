"""Use all option labels to estimate the value of retaining a paid rescue answer."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from audit_native_rescue_ranking import audit
from combine_native_rotation_evidence import centered,evidence
from fit_first_state_evidence import features
from fit_phase2_repair_policy import partition
from fit_post_native_rescue import load
from fit_native_layer_posterior import acquire
from learn_post_native_adoption import short_draws,adjusted,purchase,measure
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def dataset(root):
    groups=load(root);scored,_,_=acquire(root);short=short_draws(root)
    f=root/"short-option-rotation-development"
    bias=np.asarray(read(f/"live-smoke/MODEL.json")["position_bias"])
    baseline=read(f/"NATIVE_ENTRY_DISPUTES.json")["fusion_alternatives"]["native_override_on_fused"]
    for group,rows in groups.items():
        bank={(r["id"],r["seed"]):r for r in scored[group]}
        for r in rows:
            k=r["id"],r["seed"];prior=bank[k];q,d,a=short[k]
            vals=options(q["question"]);base=baseline[group]["choices"][f"{k[0]}/{k[1]}"][0]
            assert r["v"][0,0]==prior["target"][base]
            mat=[];other=[]
            for j,draw in enumerate((d,a or d)):
                choice=vals.index(draw["value"]);ro=draw["readout"]
                lit=features(q["question"],draw["draft"],vals)
                bx=np.eye(4)[choice]
                numeric=centered(ro["scores"]) if ro else np.zeros(4)
                mx=np.column_stack([centered(prior["scores"]["28"]),evidence(prior["draws"][:2],bias),
                    np.eye(4)[base],centered(prior["scores"]["25"]),numeric,bx,float(ro is None)*bx,
                    lit[:,0],lit[:,3],np.eye(4)[vals.index(d["value"])]])
                mat.append(mx-mx.mean(axis=0));other.append(choice)
            r.update(matrix=mat,base=base,other=other,target=prior["target"],different=[x!=base for x in other])
    return groups


def models(train):
    ids=np.unique([r["id"] for r in train]);keys=[r["id"] for r in train]
    y=np.stack([r["target"] for r in train]);res=[]
    for a in (0,1):
        x=np.stack([r["matrix"][a] for r in train]);scale=np.maximum(.05,np.sqrt(np.mean(x*x,axis=(0,1))));x=x/scale
        hs=[]
        for j in range(5):
            ct=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True));w=np.array([ct[k]/2 for k in keys])
            def loss(b):
                z=x@b;l=logsumexp(z,axis=1);p=np.exp(z-l[:,None])
                return w@(l-(y*z).sum(axis=1))+2*(b@b),np.einsum("n,ni,nij->j",w,p-y,x)+4*b
            m=minimize(loss,np.zeros(x.shape[2]),jac=True,method="L-BFGS-B");assert m.success
            hs.append(m.x)
        res.append(np.mean(hs,axis=0)/scale)
    return res


def adoption(rows,model):
    result=[]
    for r in rows:
        result.append([(r["matrix"][a][r["other"][a]]-r["matrix"][a][r["base"]])@model[a]>0 for a in (0,1)])
    return np.array(result)


def run(root):
    data=dataset(root);train=data["old"]+data["fresh"];test=data["ARC"]
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    parts=partition(train,4,"native-rescue-retain");adjust=[]
    for f in set(parts):
        source=[r for r,j in zip(train,parts) if j!=f];held=[r for r,j in zip(train,parts) if j==f]
        adjust+=adjusted(held,adoption(held,models(source)))
    decisions=adoption(test,models(train))
    old=purchase(train,test);new=purchase(adjust,test)
    out=root/"short-option-rotation-development/live-complete"
    from fit_post_native_rescue import predict
    ranking=audit(test,predict(adjust,test),decisions)
    alternatives=dict(fixed_purchases=measure(test,old,decisions),two_stage=measure(test,new,decisions))
    atomic(out/"RESCUE_OPTION_EVIDENCE.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(out/"RESCUE_ADOPTION.json"),
        layers=hash_file(out.parent/"layer-posterior/AUDIT.json"),arc=alternatives,ranking=ranking,
        scope="Conditional four-option log likelihood uses all 192 MMLU state labels for each paid branch. Inputs include native depth 25 and 28 scores, rotated entry scores and newly bought solver evidence. At inference the decision may return only the previous answer or the paid branch answer. Cross-fit paid outcomes by question before fitting buy head. Same price 0.5. No test-target labels used for fitting; the separate ranking diagnostic uses target labels. No whole-policy timing."))
    print([(k,[(v["correct"],v["gen"],v["adopt"]) for v in r["stats"].values()]) for k,r in alternatives.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
