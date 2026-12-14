"""Compare single versus four-label action fits at identical held-out questions and prices."""
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from collect_sciq_word_reviews import register
from fit_stream_second_decision import dataset
from measure_stream_review import ROOT,SEEDS,STUDY
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def learn(train,labels,test):
    ids=sorted({r["id"] for r in train});idx={k:i for i,k in enumerate(ids)}
    grouping=[idx[r["id"]] for r in train]
    assert np.all(np.bincount(grouping)==2)
    x=np.stack([r["x"] for r in train]);scale=StandardScaler().fit(x);x=scale.transform(x)
    z=scale.transform(np.stack([r["x"] for r in test]))
    y=np.array([labels[r["id"],r["seed"]] for r in train],dtype=float)
    y-=y[:,:1].copy();y[:,:,1:]/=1024.
    heads=[]
    for j in range(5):
        draw=np.random.default_rng(7001+j).choice(len(ids),len(ids),replace=True)
        w=np.bincount(draw,minlength=len(ids))[grouping]/2
        head=Ridge(alpha=20.).fit(x,y.reshape(len(x),-1),sample_weight=w)
        heads.append(head.predict(z).reshape(len(z),y.shape[1],3))
    pred=np.mean(heads,axis=0)
    return (pred[:,:,0]-.1*pred[:,:,1]).argmax(axis=1)


def evaluate(root):
    study=root/ROOT/STUDY;out=study/"gain-replicates";m=read(out/"AUDIT.json")
    for n,h in m["receipts"].items():checked_batch(out/n,h)
    reg=register(out/"REFIT_PROTOCOL.json",dict(source=hash_file(out/"AUDIT.json"),runner=hash_file(Path(__file__)),
        scope="Exploratory source-only test. Leave both seeds of each pilot question entirely out of fitting. Fixed five question-bootstrap heads, ridge 20, 0.1 per 1024 extra generated tokens. Compare four single-draw fits to a four-draw mean, equal question weights; evaluate each on the same held question's four fresh paths. Also pool with other original training rows for stop versus +128 at matched resubmission cost. Other states' original continuous traces are archived approximations for a newly seeded continuation. No independent-test labels."))
    src=dataset(root,"source");bank={(r["id"],r["seed"]):r for r in src}
    raw={(k,int(s)):np.array(v,float) for k,ss in m["matrix"].items() for s,v in ss.items()}
    pilots=[r for r in src if (r["id"],r["seed"]) in raw];assert len(pilots)==32
    old={}
    for k,r in bank.items():
        vals=r["matrix"][[0,1]].astype(float).copy()
        if not r["terminal"]:vals[1,1:]+=[1,1+r["prompt"]+r["early"]["kept"]]
        old[k]=vals
    reports={}
    for label,columns,use_archive in [("three_actions_pilot",[0,1,2],False),("two_actions_pooled",[0,2],True)]:
        pool=src if use_archive else pilots;labels={}
        if use_archive:labels["archive"]=old.copy()
        for j in range(5):
            bank_y=old.copy() if use_archive else {}
            for k,v in raw.items():
                bank_y[k]=(v.mean(axis=0) if j==4 else v[j])[columns]
            labels["mean" if j==4 else str(j)]=bank_y
        decisions={mode:{} for mode in labels}
        for k in sorted(m["matrix"]):
            train=[r for r in pool if r["id"]!=k];test=[bank[k,s] for s in SEEDS]
            for mode,y in labels.items():
                selected=learn(train,y,test)
                for s,a in zip(SEEDS,selected,strict=True):decisions[mode][k,s]=columns[int(a)]
        by_seed={}
        for s in SEEDS:
            keys=sorted(k for k,seed in raw if seed==s)
            def realized(mode):
                return np.stack([raw[k,s][:,decisions[mode][k,s]].mean(axis=0) for k in keys])
            avg=realized("mean");one=np.mean([realized(str(j)) for j in range(4)],axis=0)
            paired=avg[:,0]-one[:,0]
            n=len(keys);rng=np.random.default_rng(103313);ci=100*np.quantile(paired[rng.integers(n,size=(20000,n))].mean(axis=1),[.025,.975])
            by_seed[str(s)]=dict(n=n,means=avg.sum(axis=0).tolist(),single_average=one.sum(axis=0).tolist(),
                single_fits=[realized(str(j)).sum(axis=0).tolist() for j in range(4)],
                changed_by_draw=[sum(decisions[str(j)][k,s]!=decisions["mean"][k,s] for k in keys) for j in range(4)],
                delta_pp_paired95=ci.tolist())
            if use_archive:by_seed[str(s)]["archive"]=realized("archive").sum(axis=0).tolist()
        reports[label]=dict(by_seed=by_seed,choices={mode:{k:{str(s):d[k,s] for s in SEEDS} for k in m["matrix"]} for mode,d in decisions.items()})
    atomic(out/"REFIT.json",dict(registration=reg,independent=False,reports=reports))
    for k,v in reports.items():print(k,v["by_seed"])


if __name__=="__main__":evaluate(Path(sys.argv[1]).resolve())
