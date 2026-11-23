"""Train a cheap option readout for native prefix states left uncovered by arithmetic."""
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


def extract(q, text, values, guess):
    stem=train.stem(q); given=previous.numeric(stem); stream=previous.numeric(text)
    rows=[]
    ranked=sorted(set(values)); z=max(1,len(text))
    for value in values:
        pos=[i for v,i in stream if v==value]
        original=[i for v,i in given if v==value]
        cue=[i for i in pos if previous.CONCLUSION.search(text[max(0,i-45):i])]
        peers=[i for v,i in stream if v in values and v!=value]
        prog=guess[0]==value
        rows.append([np.log1p(len(pos)),pos[-1]/z if pos else 0.,pos[0]/z if pos else 0.,
                     np.log1p(len(cue)),cue[-1]/z if cue else 0.,bool(pos and (not peers or pos[-1]>max(peers))),
                     np.log1p(len(original)),bool(pos) and not original,len(pos)-len(original),
                     prog,guess[1]*prog,guess[2]*prog,np.log1p(guess[3])*prog,
                     ranked.index(value)/(len(ranked)-1),value==0,value==1,value<0,value.denominator!=1,
                     np.log1p(abs(float(value)))])
    return np.array(rows,float)


def evaluate(root):
    legacy=previous.legacy
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32";out=study/"archive896"
    prior=read(out/"ALLOCATION.json")
    seal=register(out/"OPTION_REGISTRATION.json",dict(code=hash_file(Path(__file__)),previous=hash_file(out/"ALLOCATION.json"),
        price=list(PRICE),scope="Retrospective five-family-fold prefix readout on the same 896 legacy questions. Preserve trusted arithmetic; allow remaining native prefixes to exit via a five-option logistic score using numerical mentions, explicit equations and cheap solver support. Fit the readout and ridge value/expected saved generation only on outer training. Use inner group splits for training readout predictions when fitting the selector and choosing the price under a 48% training budget. Apply the frozen fold-specific policy with no held labels or realized costs. Both seeds of each question are in the same fold. Compare with always continuing, aggregate conservative token-equivalents, no pipeline timing."))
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
            x[s,i]=extract(q,tok.decode(stream,skip_special_tokens=True),values,guesses[k])
            for j,label in enumerate(labels):
                answer=r"\boxed{"+label+"}";hit=int(legacy.prior.short.score(problem,answer))
                g=len(stream)+tokens(answer);total=g+len(state["prompt"])+tokens(q)
                returns[s,i,j]=[hit,g,total];gold[s,i,j]=hit
            assert sum(gold[s,i])==1
    actual=a.copy();cheap=a.copy();details={};indices=np.indices((2,n))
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
        cheap[:,te]=b[:,te]
        y=np.stack([b[:,:,0]-a[:,:,0],(a[:,:,1]-b[:,:,1])/1024],axis=-1);mask=eligible&tr
        predict=train_score(state[mask],y[mask],np.broadcast_to(group,(2,n))[mask])
        pred=predict(state.reshape(-1,state.shape[-1])).reshape(2,n,2)
        choices=[]
        for price in PRICE:
            stop=eligible&((pred[:,:,0]+price*pred[:,:,1])>0)
            cost=np.where(stop[:,:,None],b,a)[:,tr].sum(axis=1);control=o[:,tr].sum(axis=1)
            violation=max(0,(cost[:,1]/(.48*control[:,1])).max()-1,(cost[:,2]/control[:,2]).max()-1)
            criterion=(violation,-min(cost[:,0]-control[:,0]),-cost[:,0].sum(),price)
            choices.append((criterion,price,stop))
        _,price,stop=min(choices,key=lambda v:v[0])
        selected=stop&te;actual[selected]=b[selected]
        details[str(f)]=dict(price=price,selected=selected.sum(axis=1).tolist())
    from audit_range_fallback import solve
    ref=o.sum(axis=1);oracle=solve(a,cheap,ref,ref[:,0]+1)
    stats={}
    sample=np.random.default_rng(5129).integers(n,size=(10000,n))
    for j,s in enumerate(seeds):
        ca=actual[j,sample].sum(axis=1);co=o[j,sample].sum(axis=1)
        ci=np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])]
        stats[str(s)]=dict(original=ref[j].tolist(),candidate=actual[j].sum(axis=0).tolist(),
            all_exit=cheap[j].sum(axis=0).tolist(),eligible=int(eligible[j].sum()),
            paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist())
    result=dict(registration=seal,groups=prior["groups"],folds=details,results=stats,oracle=oracle,independent=False)
    atomic(out/"OPTION_EXIT.json",result)
    print(result)


if __name__=="__main__":evaluate(Path(sys.argv[1]).resolve())
