"""Fit a fixed five-head, prompt-only entry policy to the four paired scientific actions."""
from fractions import Fraction
from pathlib import Path
import json
import re
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from collect_sciq_word_reviews import roster
from fit_sciq_short_purchase import folds
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file

SEEDS=("103303","103307")


def features(q):
    text=q.rsplit(" Answer choices are ",1)[0]
    vals=np.sort(np.array([float(Fraction(n)) for n in options(q)]))
    ordered=np.sign(vals)*np.log1p(np.abs(vals))
    gaps=np.diff(ordered)
    return text,np.r_[np.log1p(len(text)),len(re.findall(r"\d+(?:\.\d+)?",text)),ordered,gaps,
                       np.mean(np.abs(gaps-gaps.mean())),np.min(np.abs(vals)),float(vals.min()<=0)]


def learn(train,test):
    a=[features(r["question"]) for r in train];b=[features(r["question"]) for r in test]
    words=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    tx=words.fit_transform([z[0] for z in a]).toarray()
    vx=words.transform([z[0] for z in b]).toarray()
    scale=StandardScaler().fit([z[1] for z in a])
    x=np.column_stack([scale.transform([z[1] for z in a]),tx])
    v=np.column_stack([scale.transform([z[1] for z in b]),vx])
    # Same policy for both seeds; action labels are paired against early on each seed before averaging.
    observations=np.array([r["outcomes"] for r in train],dtype=float)
    outcomes=(observations-observations[:,:,:1,:]).mean(axis=1)
    outcomes[:,:,1:]/=1024.
    heads=[]
    for j in range(5):
        idx=np.random.default_rng(7001+j).choice(len(train),size=len(train),replace=True)
        w=np.bincount(idx,minlength=len(train))
        m=Ridge(alpha=20.).fit(x,outcomes.reshape(len(train),-1),sample_weight=w)
        heads.append(m.predict(v).reshape(len(test),4,3))
    pred=np.mean(heads,axis=0)
    return np.argmax(pred[:,:,0]-.1*pred[:,:,1],axis=1),pred


def summary(rows,choices):
    all_data=np.array([r["outcomes"] for r in rows]);applied=all_data[np.arange(len(rows)),:,choices,:]
    return dict(choices=np.bincount(choices,minlength=4).tolist(),actual=applied.sum(axis=0).tolist(),
                early=all_data[:,:,0,:].sum(axis=0).tolist(),fixed_by_arm=all_data.sum(axis=0).tolist())


def run(root):
    f=root/"short-option-rotation-development";src=f/"mmlu-transfer/science-training/sciq";word=src/"word-numbers";out=word/"action-matrix"
    sv=read(out/"MATRIX.json")
    banks={"digit":list(map(json.loads,(src/"train.jsonl").read_text().splitlines())),"word":roster(word,"training")}
    rows=[]
    for form,qs in banks.items():
        for q in qs:
            rows.append(dict(id=q["id"],question=q["question"],form=form,outcomes=[sv["matrix"][q["id"]][s] for s in SEEDS]))
    cv=folds(rows,5);chosen=np.zeros(len(rows),int);oof=np.empty((len(rows),4,3))
    for j in range(5):
        tr=[r for r in rows if cv[r["id"]]!=j];ix=[i for i,r in enumerate(rows) if cv[r["id"]]==j]
        chosen[ix],oof[ix]=learn(tr,[rows[i] for i in ix])
    report=summary(rows,chosen);form_holdouts={}
    for form in banks:
        tr=[r for r in rows if r["form"]!=form];te=[r for r in rows if r["form"]==form]
        ix,_=learn(tr,te);form_holdouts[form]=summary(te,ix)
    eligible=all(report["actual"][i][0]>report["early"][i][0] for i in range(2))
    atomic(out/"ENTRY_Q.json",dict(independent=False,runner=hash_file(Path(__file__)),matrix_hash=hash_file(out/"MATRIX.json"),
        feature_scope="Visible question text and offered values before any paid action. TF-IDF vocabulary, numerical scaling and five question-bootstrap ridge regressions fit inside training folds only.",
        utility="mean predicted paired correctness gain minus 0.1 per 1024 predicted additional generated tokens; same training and selection units. Predicted total tokens recorded separately. No target labels, seed-specific features, or tuning on ARC.",
        folds=cv,grouped_cv=report,form_holdouts=form_holdouts,eligible_for_development=eligible,
        chosen={r["id"]:int(i) for r,i in zip(rows,chosen,strict=True)},predicted_differences=oof.tolist()))
    print(report,"holdouts",form_holdouts,"eligible",eligible)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
