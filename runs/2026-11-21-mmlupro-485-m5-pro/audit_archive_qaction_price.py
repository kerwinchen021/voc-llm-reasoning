"""Compare upstream Q-action cost features and continuous source-calibrated thresholds."""
from fractions import Fraction
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

import audit_archived_math_concordance as previous
from audit_archived_prefix_allocation import PRICE, groups, train_score
import freeze_abstention_budget as train
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file, MODEL
from voc_baseline.data import Problem


from audit_archived_option_exit import extract
from stochastic_voc.mathqa_original_phase_cost_analysis import feature_layout


def budget_threshold(ordering, eligible, tr, a, b, original):
    indices = np.where(eligible & tr)
    scores = ordering[indices]
    order = np.argsort(-scores,kind="stable")
    v = scores[order]
    s, i = indices[0][order], indices[1][order]
    start = a[:,tr].sum(axis=1)
    cap = original[:,tr].sum(axis=1)[:,1:] * np.array([.48,1.])
    change = b[s,i,1:] - a[s,i,1:]
    cumul = np.stack([np.cumsum(change*(s==seed)[:,None],axis=0)+start[seed,1:] for seed in range(2)],axis=1)
    # Ties are atomic so deployment can reproduce the calibration rule.
    ends = np.r_[v[1:]!=v[:-1],True]
    feasible = np.flatnonzero(ends & (cumul<=cap).all(axis=(1,2)))
    if (start[:,1:]<=cap).all():return float(v[0]+1)
    return float(v[feasible[0]] if feasible.size else v[-1])


def evaluate(root):
    legacy=previous.legacy
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32";out=study/"archive896"
    prior=read(out/"ALLOCATION.json")
    seal=register(out/"QACTION_REGISTRATION.json",dict(code=hash_file(Path(__file__)),previous=hash_file(out/"OPTION_EXIT.json"),
        loader=hash_file(Path(extract.__code__.co_filename)),phase_features=hash_file(Path(feature_layout.__code__.co_filename)),
        scope="Retrospective paired ablation. Same folds and option readout as OPTION_EXIT. Calibrate a continuous cutoff on outer TRAINING realized costs to stop the fewest highest-ranked states meeting both seeds' 48% generation budget and no total increase. Compare ranking predicted hit gain per saved token, with and without the already observable Original70 action and native state features; compare a high-predicted-cost greedy ranking. No held outcomes/costs used for decisions."))
    rows={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines())}
    ids=sorted(rows);index_by={k:i for i,k in enumerate(ids)};n=len(ids);seeds=list(legacy.SEEDS)
    group,fold=groups(ids,rows);assert len(set(group))==prior["groups"]
    tok=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    def tokens(text):return len(tok.encode(text,add_special_tokens=False))
    with ZipFile(train.MATHQA) as z:author=json.loads(z.read("train.json"))
    qs=[train.stem(rows[k]["question"]) for k in ids];gram=train.SOURCE.overlap.trigrams;sig=train.program.source.exposure.signature
    forbidden={sig(q) for q in qs}
    source=[i for i in read(study/"FROZEN.json")["program_bank_ids"] if sig(author[i]["Problem"]) not in forbidden]
    near=train.SOURCE.overlap.nearest({j:gram(q) for j,q in enumerate(qs)}, {i:gram(author[i]["Problem"]) for i in source})
    bank,lookup=train.bank_index(author,[i for i in source if near[i][1]<.85])
    guesses={k:train.program.propose(rows[k]["question"],bank,lookup) for k in ids}
    a=np.zeros((2,n,3),dtype=int);o=a.copy();eligible=np.zeros((2,n),bool)
    x=np.zeros((2,n,5,19)); gold=np.zeros((2,n,5),int); returns=np.zeros((2,n,5,3),int)
    extra={}
    for path,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        p=Path(path);assert hash_file(p)==h
        d=read(p);s=seeds.index(d["seed"])
        for k,ref,c in zip(d["ids"],d["arms"]["original70"]["rows"],d["arms"]["candidate"]["rows"],strict=True):
            i=index_by[k];row=rows[k];q=row["question"];problem=Problem(k,q,row["answer"],row["grader"])
            native=ref if c["route"] in ("projected","two_projected") else c
            def bill(r):
                hit,g=legacy.regrade(r,problem)
                t=previous.submitted.inputs(r,q,tok)[1]
                if r["route"] in legacy.PROGRAMS:
                    g+=tokens(r"\boxed{"+str(r["prediction"])+"}");t+=tokens(q)
                return hit,g,g+t
            o[s,i]=bill(ref);a[s,i]=bill(native)
            if native["route"] in legacy.PROGRAMS:continue
            eligible[s,i]=True
            labels=q.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
            values=list(map(Fraction,labels));state=native["original_state"]; stream=state["reasoning"]
            extra[s,i]=feature_layout(problem,native)[3]
            x[s,i]=extract(q,tok.decode(stream,skip_special_tokens=True),values,guesses[k])
            for j,label in enumerate(labels):
                answer=r"\boxed{"+label+"}";hit=int(legacy.prior.short.score(problem,answer))
                g=len(stream)+tokens(answer);total=g+len(state["prompt"])+tokens(q)
                returns[s,i,j]=[hit,g,total];gold[s,i,j]=hit
            assert sum(gold[s,i])==1
    phase=np.zeros((2,n,len(next(iter(extra.values())))))
    for (j,i),v in extra.items():phase[j,i]=v
    names=("calibrated","calibrated_qaction","greedy_saved_tokens")
    actual={name:a.copy() for name in names};details={};indices=np.indices((2,n))
    def readout(mask):
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500))
        model.fit(x[mask].reshape(-1,19),gold[mask].reshape(-1))
        logits=model.decision_function(x.reshape(-1,19)).reshape(2,n,5)
        scores=np.exp(logits-logits.max(axis=-1,keepdims=True))
        return scores/scores.sum(axis=-1,keepdims=True)
    for f in range(5):
        tr=fold!=f;te=~tr
        scores=readout(eligible&tr)
        for inner in range(5):
            if inner==f:continue
            validate=fold==inner
            scores[:,validate]=readout(eligible&tr&~validate)[:,validate]
        best=scores.argmax(axis=2); top=x[indices[0],indices[1],best]
        sorted_scores=np.sort(scores,axis=2)
        state=np.concatenate([top,sorted_scores[:,:,[-1,-2]],(sorted_scores[:,:,-1]-sorted_scores[:,:,-2])[:,:,None]],axis=2)
        b=returns[indices[0],indices[1],best].copy();b[~eligible]=a[~eligible]
        y=np.stack([b[:,:,0]-a[:,:,0],(a[:,:,1]-b[:,:,1])/1024],axis=-1);mask=eligible&tr
        details[str(f)]={}
        for name in names:
            v=state if name=="calibrated" else np.concatenate([state,phase],axis=2)
            predict=train_score(v[mask],y[mask],np.broadcast_to(group,(2,n))[mask])
            pred=predict(v.reshape(-1,v.shape[-1])).reshape(2,n,2)
            # Among beneficial stops preserve the gain ranking. For harmful stops, prefer the
            # smallest predicted correctness loss per 1024 saved tokens.
            ratio=pred[:,:,0]/np.maximum(.02,pred[:,:,1])
            ordering=np.where(pred[:,:,0]>=0,100+pred[:,:,0],ratio)
            if name=="greedy_saved_tokens":ordering=pred[:,:,1]
            cut=budget_threshold(ordering,eligible,tr,a,b,o)
            selected=eligible & te & (ordering>=cut)
            actual[name][selected]=b[selected]
            details[str(f)][name]=dict(cut=cut,selected=selected.sum(axis=1).tolist())
    stats={}
    sample=np.random.default_rng(5129).integers(n,size=(10000,n))
    for j,s in enumerate(seeds):
        stats[str(s)]={}
        for name,arm in actual.items():
            ca=arm[j,sample].sum(axis=1);co=o[j,sample].sum(axis=1)
            ci=np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])]
            stats[str(s)][name]=dict(total=arm[j].sum(axis=0).tolist(),
                paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist())
    result=dict(registration=seal,groups=prior["groups"],folds=details,original=o.sum(axis=1).tolist(),results=stats,independent=False)
    atomic(out/"QACTION.json",result)
    print(stats)


if __name__=="__main__":evaluate(Path(sys.argv[1]).resolve())
