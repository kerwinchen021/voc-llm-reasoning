"""Group-held-out action allocation on the legacy MathQA prefix replay."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

import audit_archived_math_concordance as previous
import freeze_abstention_budget as train
from audit_range_fallback import solve
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file, MODEL
from voc_baseline.data import Problem

PRICE=(0,.01,.02,.04,.08,.16,.32,.64,1.28,2.56,5.12,10.24,1e4)


def groups(ids, data):
    gram=train.SOURCE.overlap.trigrams
    qs=[train.stem(data[k]["question"]) for k in ids]
    grams=[gram(q) for q in qs]
    signatures=[train.program.source.exposure.signature(q) for q in qs]
    pairs=[(i,i) for i in range(len(ids))]
    for i,g in enumerate(grams):
        for j in range(i):
            h=grams[j]
            if signatures[i]==signatures[j] or (min(len(g),len(h))>=.85*max(len(g),len(h)) and g and len(g&h)>=.85*len(g|h)):
                pairs.append((i,j))
    ii,jj=zip(*pairs)
    _, labels=connected_components(coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(qs),len(qs))),directed=False)
    blocks={}
    for i,group in enumerate(labels):blocks.setdefault(group,[]).append(i)
    buckets=[0]*5; folds=np.zeros(len(ids),int)
    for group in sorted(blocks.values(),key=lambda rows:(-len(rows),sha256(("archive-allocation/"+ids[rows[0]]).encode()).digest())):
        f=int(np.argmin(buckets));buckets[f]+=len(group);folds[group]=f
    return labels,folds


def train_score(x,y,group):
    standard=StandardScaler().fit(x)
    z=np.clip(standard.transform(x),-4,4)
    labels=np.unique(group)
    heads=[]
    for j in range(5):
        sample=np.random.default_rng(5119+j).choice(labels,len(labels))
        multiplicities=Counter(sample)
        w=np.array([multiplicities[g] for g in group])
        heads.append(Ridge(alpha=32).fit(z,y,sample_weight=w))
    def score(v):
        v=np.clip(standard.transform(v),-4,4)
        return np.mean([head.predict(v) for head in heads],axis=0)
    return score


def run(root):
    legacy=previous.legacy
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32"
    out=study/"archive896";src=legacy.OUTPUT/"AUDIT.json"
    registration=register(out/"ALLOCATION_REGISTRATION.json",dict(runner=hash_file(Path(__file__)),prior=hash_file(out/"AUDIT.json"),
        source=hash_file(src),price=list(PRICE),target=.48,
        scope="Retrospective selector diagnostic, five outer folds by connected masked wording/trigram similarity >=0.85, both seeds grouped. Start with retain_trusted, allow a valid arithmetic proposal to terminate after the original native prefix even when the core retriever would abstain. Five group-bootstrap ridge heads predict paired hit delta and saved generation, choose price using outer-training rows only with 48% generation ceiling and no increase in upper billed total. Held-fold decisions use no outcomes or batch costs. Compare oracle shared per-question switches, holdout counts and paired uncertainty. Uses exposed legacy validation data and immutable receipts, no new deployed policy or latency estimate."))
    data={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines())}
    ids=sorted(data);n=len(ids);where={k:i for i,k in enumerate(ids)};seeds=list(legacy.SEEDS)
    group,fold=groups(ids,data)
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    def tokens(s):return len(tokenizer.encode(s,add_special_tokens=False))
    with ZipFile(train.MATHQA) as z:author=json.loads(z.read("train.json"))
    qs=[train.stem(data[k]["question"]) for k in ids]
    gram=train.SOURCE.overlap.trigrams
    sig=train.program.source.exposure.signature
    forbidden={sig(q) for q in qs}
    source=[i for i in read(study/"FROZEN.json")["program_bank_ids"] if sig(author[i]["Problem"]) not in forbidden]
    near=train.SOURCE.overlap.nearest({j:gram(q) for j,q in enumerate(qs)}, {i:gram(author[i]["Problem"]) for i in source})
    source=[i for i in source if near[i][1]<.85];assert len(source)==read(out/"AUDIT.json")["bank_size"]
    bank,index=train.bank_index(author,source)
    lookup={k:train.program.propose(data[k]["question"],bank,index) for k in ids}
    a=np.zeros((2,n,3),dtype=int);b=a.copy();o=a.copy()
    eligible=np.zeros((2,n),bool);features=np.zeros((2,n,14));seen=set()
    for name,h in read(src)["batch_hashes"].items():
        path=Path(name);assert hash_file(path)==h
        raw=read(path);sj=seeds.index(raw["seed"])
        for k,ref,old in zip(raw["ids"],raw["arms"]["original70"]["rows"],raw["arms"]["candidate"]["rows"],strict=True):
            i=where[k];q=data[k];p=Problem(k,q["question"],q["answer"],q["grader"])
            assert (sj,k) not in seen;seen.add((sj,k))
            current=ref if old["route"] in ("projected","two_projected") else old
            query=tokens(q["question"])
            def bill(row):
                hit,gen=legacy.regrade(row,p)
                hi=previous.submitted.inputs(row,p.question,tokenizer)[1]
                if row["route"] in legacy.PROGRAMS:
                    gen+=tokens(r"\boxed{"+str(row["prediction"])+"}");hi+=query
                return hit,gen,gen+hi
            a[sj,i]=bill(current);o[sj,i]=bill(ref);b[sj,i]=a[sj,i]
            val,sim,cons,votes=lookup[k]
            if current["route"] in legacy.PROGRAMS or val is None:continue
            state=current["original_state"]; stream=state["reasoning"]
            text=tokenizer.decode(stream,skip_special_tokens=True);all_numbers=previous.numeric(text)
            pos=[j for v,j in all_numbers if v==val];given=[v for v,_ in previous.numeric(qs[i])]
            ans=r"\boxed{"+str(val)+"}";gen=len(stream)+tokens(ans)
            b[sj,i]=[int(legacy.prior.short.score(p,ans)),gen,gen+len(state["prompt"])+query]
            eligible[sj,i]=True
            features[sj,i]=[sim,cons,np.log1p(votes),np.log1p(len(pos)),pos[-1]/max(1,len(text)) if pos else 0.,
                any(previous.CONCLUSION.search(text[max(0,j-45):j]) for j in pos),val in given,np.log1p(len(given)),
                np.log1p(len(all_numbers)),np.log1p(len(set(v for v,_ in all_numbers))),len(stream)/256.,
                np.log1p(len(qs[i])),np.log1p(query),current is ref]
    prev=read(out/"AUDIT.json")
    for i,s in enumerate(seeds):
        assert a[i].sum(axis=0).tolist()==[prev["totals"][str(s)]["retain_trusted"][k] for k in (0,1,3)]
    assert len(seen)==2*n
    oracle=solve(a,b,o.sum(axis=1),o.sum(axis=1)[:,0]+1)
    actual=a.copy();details={}
    for f in range(5):
        tr=fold!=f;te=~tr;trainmask=eligible&tr
        y=np.stack([b[:,:,0]-a[:,:,0],(a[:,:,1]-b[:,:,1])/1024],axis=-1)
        predict=train_score(features[trainmask],y[trainmask],np.broadcast_to(group,(2,n))[trainmask])
        pred=predict(features.reshape(-1,14)).reshape(2,n,2)
        choices=[]
        for price in PRICE:
            stop=eligible & ((pred[:,:,0]+price*pred[:,:,1])>0)
            cost=np.where(stop[:,:,None],b,a)[:,tr].sum(axis=1)
            control=o[:,tr].sum(axis=1)
            violation=max(0,(cost[:,1]/(.48*control[:,1])).max()-1,(cost[:,2]/control[:,2]).max()-1)
            criterion=(violation,-min((cost[:,0]-control[:,0]).tolist()),-cost[:,0].sum(),price)
            choices.append((criterion,price,stop))
        _,price,stop=min(choices,key=lambda x:x[0])
        selected=stop&te;actual[selected]=b[selected]
        details[str(f)]=dict(n=int(te.sum()),price=price,selected=selected.sum(axis=1).tolist())
    sample=np.random.default_rng(5129).integers(n,size=(10000,n))
    result={}
    for i,s in enumerate(seeds):
        ca=actual[i,sample].sum(axis=1);co=o[i,sample].sum(axis=1)
        ci=np.c_[100*(ca[:,0]-co[:,0])/n,100*(1-ca[:,1:]/co[:,1:])]
        result[str(s)]=dict(original=o[i].sum(axis=0).tolist(),candidate=actual[i].sum(axis=0).tolist(),
            paired95=np.quantile(ci,[.025,.975],axis=0).T.tolist(),eligible=int(eligible[i].sum()))
    report=dict(registration=registration,n=n,groups=int(len(set(group))),folds=details,results=result,
                oracle=oracle,independent=False)
    atomic(out/"ALLOCATION.json",report)
    print(report)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
