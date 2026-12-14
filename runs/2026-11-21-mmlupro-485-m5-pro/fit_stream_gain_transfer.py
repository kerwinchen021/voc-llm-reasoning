"""Isolate action-gain estimation with identical frozen cost forecasts and batch budgets."""
from fractions import Fraction
from pathlib import Path
import re
import sys
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer
from collect_sciq_word_reviews import register
from fit_stream_review import predict,summary
from fit_stream_second_decision import dataset
from measure_stream_review import ROOT,STUDY,batches,FIRST
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from price_stream_reuse import actual_reuse,price


def add_visible(root,role,rows,tok):
    bank={}
    for _,(_,qs,ctrl,_,_) in batches(root,role):
        for q,c in zip(qs,ctrl,strict=True):
            notes=tok.decode(c["original_state"]["reasoning"][:FIRST],skip_special_tokens=True)
            bank[q["id"],c["seed"]]=(q["question"],notes)
    for r in rows:
        q,t=bank[r["id"],r["seed"]]
        vals=[Fraction(s) for s in options(q)]
        numbers=[Fraction(s) for s in re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?(?:/\d+)?",t) if not s.endswith("/0") and not re.search(r"/0+$",s)]
        hit=[vals.index(v) for v in numbers if v in vals]
        e=r["early"]["choice"]
        numeric=np.r_[len(t),len(numbers),len(set(numbers)),len(hit),len(set(hit)),hit.count(e),
            bool(hit) and hit[-1]==e,t.count("="),t.count("?"),t.count("\n"),len(set(t.lower().split())&set(q.lower().split()))]
        r.update(note=t,question=q.split(" Answer choices are ",1)[0],numeric=numeric,
                 family="MMLU" if r["panel"]=="MMLU" else "SciQ" if "SciQ" in r["panel"] else "ARC")


def estimate(train,test,content):
    def matrix(rows):return np.array([np.r_[r["x"],r["numeric"]] if content else r["x"] for r in rows],float)
    x=matrix(train);z=matrix(test)
    if content:
        # Fit all transforms within the training collection.
        for key in ("question","note"):
            vector=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
            tx=vector.fit_transform([r[key] for r in train])
            lsa=TruncatedSVD(n_components=min(12,tx.shape[1]-1,tx.shape[0]-1),random_state=7011).fit(tx)
            x=np.c_[x,lsa.transform(tx)];z=np.c_[z,lsa.transform(vector.transform([r[key] for r in test]))]
    m=np.array([r["matrix"][:,0] for r in train]);y=m[:,1:]-m[:,:1]
    keys=sorted(set(r["id"] for r in train));position={k:i for i,k in enumerate(keys)}
    ids=[position[r["id"]] for r in train];assert all(np.bincount(ids)==2)
    heads=[]
    for j in range(5):
        draw=np.random.default_rng(7001+j).choice(len(keys),len(keys),replace=True)
        w=np.bincount(draw,minlength=len(keys))[ids]/2
        model=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=8,random_state=7001+j,n_jobs=1)
        model.fit(x,y,sample_weight=w);heads.append(model.predict(z))
    return np.c_[np.zeros(len(test)),np.mean(heads,axis=0)]


def route(rows,scores,fraction):
    sel=np.zeros(len(rows),int)
    for b in dict.fromkeys(r["batch"] for r in rows):
        ix=[i for i,r in enumerate(rows) if r["batch"]==b];rr=[rows[i] for i in ix]
        sel[ix],_,_=price(scores[ix],[r["early"] for r in rr],[r["prompt"] for r in rr],[r["terminal"] for r in rr],fraction)
    return sel


def run(root):
    study=root/ROOT/STUDY
    protocol=register(study/"GAIN_TRANSFER_PROTOCOL.json",dict(runner=hash_file(Path(__file__)),cost=hash_file(study/"REUSE_FROZEN.json"),
         scope="Exploratory source-transfer comparison, keep identical first-stage budget and original-reuse cost predictions. Change only predicted accuracy differences. Five source question bootstraps, 60 randomized trees per head, min leaf 8 observations. Text family uses only visible 64-token notes and question, training-only vocabularies/LSA. First compare original 104; expanded adds measured exposed examples outside held target family. For MMLU its nonoverlapping original 96 remain in training, for SciQ remove even the original 8 SciQ pilot from expanded, for ARC hold both ARC splits out. No formal reserve scoring."))
    src=dataset(root,"source");all_test=dataset(root,"transfer")
    tok=Tokenizer.from_file(str(MODEL.parent/"tokenizer.json"))
    add_visible(root,"source",src,tok);add_visible(root,"transfer",all_test,tok)
    frozen=read(study/"FROZEN.json");fraction=read(study/"REUSE_FROZEN.json")["fraction"];result={}
    for panel in sorted(set(r["panel"] for r in all_test)):
        rr=[r for r in all_test if r["panel"]==panel]
        family=rr[0]["family"];expanded=[r for r in src if r["family"]!=family or family=="MMLU"]+[r for r in all_test if r["family"]!=family]
        forecasts=predict(frozen["model"],[r["x"] for r in rr])
        one={}
        for label,train,content in (("frozen_linear",src,False),("nonlinear",src,False),("visible_text",src,True),("expanded_text",expanded,True)):
            assert set(r["id"] for r in train).isdisjoint(r["id"] for r in rr)
            scores=forecasts.copy()
            if label!="frozen_linear":scores[:,:,0]=estimate(train,rr,content)
            chosen=route(rr,scores,fraction)
            one[label]=dict(training_questions=len(set(r["id"] for r in train)),by_seed=summary([actual_reuse(r) for r in rr],chosen))
        result[panel]=one
        print(panel,{k:[z["actual"][0] for z in v["by_seed"].values()] for k,v in one.items()},flush=True)
    atomic(study/"GAIN_TRANSFER.json",dict(protocol=protocol,independent=False,results=result))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
