"""Estimate the incremental value and cost of continuing from a paid 128-token probe."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc

ACTIONS=("early", "read256", "original70")
PRICES=(0.,.05,.1,.2,.4,.8,1.6,3.2,6.4)


def panel(probe, late):
    rows=[]
    for k,s in sorted(probe.items()):
        q=late[k]
        score=np.array(s["scores"])
        ranked=np.sort(score)[::-1]
        p=np.exp(score-ranked[0]);p/=p.sum()
        x=[len(p),q["prefix_submitted"]/100,s["generated"],ranked[0],ranked[0]-ranked[1],
           ranked[0]-ranked[-1],p.max(),-p@np.log(p)]
        hits=[s["correct"],q["correct"],q["original_correct"]]
        # For both continue branches pay the prompt + 128 split submission in
        # addition to the initial prompt. The 256 readout and Q are alternatives.
        generated=np.array([128,q["prefix_generated"]+q["generated"],q["original_gen"]])+s["generated"]
        resubmit=q["prefix_submitted"]+128
        submitted=np.array([q["prefix_submitted"],resubmit+q["prefix_submitted"]+q["submitted"],
                            resubmit+q["original_sub"]])+s["submitted"]
        qid=k.rsplit("/",1)[0]
        rows.append(dict(id=qid,seed=q["seed"],x=x,hit=hits,gen=generated,total=generated+submitted,
                         control_correct=q["original_correct"],control_gen=q["original_gen"],control_total=q["original_gen"]+q["original_sub"]))
    return rows


def fit(train,test):
    x=np.array([r["x"] for r in train]);z=np.array([r["x"] for r in test])
    hits=np.array([r["hit"] for r in train]);gen=np.array([r["gen"] for r in train])/1024.
    y=np.c_[hits[:,1:]-hits[:,:1],gen[:,1:]-gen[:,:1]]
    # The two seeds of each question share a total weight of one.
    model=make_pipeline(StandardScaler(),Ridge(alpha=30))
    model.fit(x,y,ridge__sample_weight=np.full(len(train),.5))
    return model.predict(z)


def choose(pred,price):
    gains=pred[:,:2]-price*np.maximum(0,pred[:,2:])
    return np.argmax(np.c_[np.zeros(len(pred)),gains],axis=1)


def evaluate(rows,picks):
    out={}
    for row,pick in zip(rows,picks,strict=True):
        a=int(pick)
        s=out.setdefault(str(row["seed"]),Counter())
        s.update(n=1,correct=int(row["hit"][a]),gen=int(row["gen"][a]),total=int(row["total"][a]),
                 control_correct=row["control_correct"],control_gen=row["control_gen"],control_total=row["control_total"])
        s[ACTIONS[a]]+=1
    return out


def run(root):
    dest=root/"mmlu-author-unused-direct-fallback"/"metal"
    early_file=dest/"PROGRESSIVE_READOUT.json";late_file=dest/"FIRST_STATE_READOUT.json"
    early=read(early_file);late=read(late_file)
    assert early["source_sha256"]==portable_voc.hash_file(late_file)
    train=panel(early["old"],late["old"]["cases"])
    folds=[int.from_bytes(sha256(r["id"].encode()).digest()[:4],"big")%5 for r in train]
    held=np.zeros((len(train),4))
    for fold in range(5):
        test=[i for i,f in enumerate(folds) if f==fold]
        keep=[r for r,f in zip(train,folds,strict=True) if f!=fold]
        held[test]=fit(keep,[train[i] for i in test])
    table={str(p):evaluate(train,choose(held,p)) for p in PRICES}
    feasible=[p for p in PRICES if all(2*r["gen"]<=r["control_gen"] for r in table[str(p)].values())]
    def key(price):
        values=table[str(price)].values()
        return min(r["correct"]-r["control_correct"] for r in values),sum(r["correct"] for r in values),-sum(r["total"] for r in values)
    price=max(feasible,key=key)
    test=panel(early["fresh"],late["fresh"]["cases"])
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    transfer=evaluate(test,choose(fit(train,test),price))
    atomic(dest/"PREFIX_CONTINUATION_VALUE.json",dict(selected_price=price,out_of_fold=table,transfer=transfer,
        source_sha256=portable_voc.hash_file(early_file),runner_sha256=portable_voc.hash_file(Path(__file__)),
        independent=False,scope="Estimate paired future correctness gain and incremental output tokens from 128-token scores and submitted prompt length. Qwen frozen. Five question-disjoint training folds, then one fit on first 96 questions and one transfer to second exposed 96. Both seeds per question; fixed ridge 30. Full readout and resume token bills as in the parent. Trajectory replay, no composed policy wall time."))
    print(price,table[str(price)],transfer)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
