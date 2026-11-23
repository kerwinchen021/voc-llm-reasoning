"""Estimate improve/spoil probabilities separately and adapt first-answer accuracy using development data."""
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_short_continuation_value import extension_prediction
from fit_short_repair_value import fit,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_first_pass_blind import archived_rows,historical
from mmlupro_initial_cap_checkpoint import checked_batch,controls
from mmlupro_v60_submitted_audit import read
from train_short_pairwise_ranking import assemble,measure
from transfer_legacy_continuation import history,forecast,metrics
from validate_legacy_continuation_policy import older,binary,PRICE
import portable_voc

HASH=portable_voc.hash_file


def starting_hits(root,year,ids):
    if year=="477":
        _,_,seeds,blocks=controls(root,year);receipts,_=historical(root)
        first=read(root/"mmlupro-477-full-batch-development/AUDIT.json")
        batches=((keys,archived_rows(root,receipts,first,name,keys,seed,short))
                 for name,keys,seed,short,_,_ in blocks if seed==seeds[0])
    else:
        parent=read(root/"mmlupro-first-pass-blind-485-development/AUDIT.json")
        def source():
            for digest in parent["batches"].values():
                b=checked_batch(root/digest["path"],digest["sha256"])
                if b["seed"]==102529:yield b["ids"],b["rows"]
        batches=source()
    hits={}
    for keys,rows in batches:
        for k,row in zip(keys,rows,strict=True):
            early=row["profiles"]["112"]
            if len(row["draw"]["token_ids"])>112:
                assert k not in hits and early["direct_choice"] is None
                hits[k]=int(early["readout"]["correct"])
    return np.array([hits[k] for k in ids])


def chance(x,target,z):
    if len(np.unique(target))<2:
        return np.full(len(z),(sum(target)+.5)/(len(target)+1))
    scale=StandardScaler().fit(x)
    reg=LogisticRegression(C=.1,max_iter=300).fit(scale.transform(x),target)
    return reg.predict_proba(scale.transform(z))[:,1]


def conditionals(x,y,start,z):
    wrong=start==0
    assert np.all(y[wrong,0]>=0) and np.all(y[~wrong,0]<=0)
    fix=chance(x[wrong],y[wrong,0]>0,z)
    lose=chance(x[~wrong],y[~wrong,0]<0,z)
    return fix,lose


def gain(first,fix,loss):
    return (1-first)*fix-first*loss


def summarize(start,y):
    n0=int((start==0).sum());n1=len(y)-n0
    return dict(eligible=len(y),first_correct=n1,first_wrong=n0,
                fixes=int((y[:,0]>0).sum()),losses=int((y[:,0]<0).sum()),
                fix_given_wrong=float((y[:,0]>0).sum()/n0),loss_given_correct=float((y[:,0]<0).sum()/n1))


def run(root):
    portable_voc.bridge()
    a,x,y,_=older(root);b,z,v,_=history(root)
    s=starting_hits(root,"477",a);t=starting_hits(root,"485",b)
    assert set(a).isdisjoint(b)
    fix,loss=conditionals(x,y,s,z)
    first=chance(x,s,z);est=forecast(x,y,z,"forest")
    conditional=np.column_stack([gain(first,fix,loss),est[:,1]])
    validation=dict(older=summarize(s,y),newer=summarize(t,v),calibrated=metrics(v,conditional),
                    historical_gate=binary(v,conditional[:,0]>PRICE*112*np.maximum(0,conditional[:,1])/1024.))
    # One paired comparison per distinct greedy question. These intervals
    # condition on the fitted rule and the already observed long continuation.
    gate=conditional[:,0]>PRICE*112*np.maximum(conditional[:,1],0)/1024.
    rng=np.random.default_rng(44512)
    sample=rng.integers(len(v),size=(10000,len(v)))
    delta=(gate.astype(float)-1)[:,None]*v
    validation["against_always"]=dict(skipped=int((~gate).sum()),
        correct_delta=int(delta[:,0].sum()),incremental_gen_delta=int(round(112*delta[:,1].sum())),
        accuracy_delta_pp=float(100*delta[:,0].mean()),
        accuracy_delta_95_pp=(100*np.quantile(delta[:,0][sample].mean(axis=1),[.025,.975])).tolist(),
        gen_delta_95_per_eligible_question=(112*np.quantile(delta[:,1][sample].mean(axis=1),[.025,.975])).tolist())
    bothx=np.vstack([x,z]);bothy=np.vstack([y,v]);boths=np.r_[s,t];pools=assemble(root);groups={}
    for name,rs in pools.items():
        train=[r for k,rows in pools.items() if k!=name for r in rows]
        held=[r for r in rs if r["paired"]]
        assert {r["id"] for r in train}.isdisjoint(r["id"] for r in held)
        extra=[dict(r,can_extend=bool(r["available"][3])) for r in train if r["paired"]]
        native=extension_prediction(extra,held);base=predict(held,fit(train))
        obs=np.stack([r["x"] for r in held]);fix,loss=conditionals(bothx,bothy,boths,obs)
        old_p=chance(bothx,boths,obs)
        # Feature 2 is the observed first-draft length finish flag. All capped
        # first states have first correctness even when a continuation was never run.
        capped=[r for r in train if r["x"][2]]
        assert capped
        native_p=chance(np.stack([r["x"] for r in capped]),np.array([r["v"][0,0] for r in capped]),obs)
        groups[name]=dict(native_capped_training=len(capped),results={})
        for label,g in (("native",native[:,0]),("historical_first",gain(old_p,fix,loss)),
                        ("native_first",gain(native_p,fix,loss)),("blend",.5*(native[:,0]+gain(native_p,fix,loss)))):
            # The cost and first three heads remain identical across ablations.
            ext=native.copy();ext[:,0]=g
            pred=np.concatenate([base,ext[:,None,:]],axis=1)
            u=np.column_stack([np.zeros(len(held)),pred[:,:,0]-PRICE*np.maximum(pred[:,:,1],0)])
            u[~np.stack([r["available"] for r in held])]=-np.inf;acts=u.argmax(axis=1)
            allowed=np.array([r["available"][3] for r in held])
            real=np.stack([r["menu"][3,:2]-r["menu"][0,:2] for r in held]).astype(float);real[:,1]/=1024.
            groups[name]["results"][label]=dict(stats=measure(held,acts),quality=metrics(real[allowed],ext[allowed]),
                choices={r["id"]+"/"+str(r["seed"]):int(k) for r,k in zip(held,acts,strict=True)})
    folder=root/"short-draft-continuation-development"
    atomic(folder/"CONDITIONAL_CONTINUATION_GAIN.json",dict(independent=False,source=HASH(folder/"GREEDY_SOURCE_TRANSFER.json"),
           runner=HASH(Path(__file__)),historical=validation,groups=groups,
           scope="Fit separate regularized probabilities of fixing an incorrect first answer and spoiling a correct one. First-answer correctness is predicted from paid draft features at deployment. On 485 fit all components on 477 only. For native four-action transfers use both historical sources for transitions, all capped first drafts from non-held native groups for the initial correctness calibration, and the same native cost model across arms. Use only observed action receipts when scoring. No independent evaluation or new model inference."))
    print(validation)
    for k,r in groups["ARC"]["results"].items():print(k,[(p,w["correct"],w["gen"]) for p,w in r["stats"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
