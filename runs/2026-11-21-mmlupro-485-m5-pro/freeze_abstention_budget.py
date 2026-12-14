"""Freeze a query-batch budget policy on the two previously measured five-option MathQA cohorts."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_disjoint_program_action import clean_bank
from buy_native_answer import ROOT, SEEDS
from collect_menu_training_returns import REL
from collect_sciq_word_reviews import register
from fit_allocation_source_q import features as prompt_features
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from reserve_fresh_numeric_panels import SOURCE
from reserve_next_author_numeric import MATHQA,MATHQA_SHA,numeric_options,pack_row
from stage_range_training import lines
from stage_sciq_numeric_training import stem
from stochastic_voc import mathqa_program_retrieval_development as program
from stochastic_voc import mathqa_program_retrieval_confirm as confirm
from tokenizers import Tokenizer
from voc_baseline.grading import grade_answer

ACTIONS=("short","original","program")
BATCH=8


def question(author,k):
    r=author[int(k.rsplit(":",1)[1])]
    opts=numeric_options(r["options"])
    if not opts or len(opts)!=5:return None
    label=r["correct"].strip().lower()
    if label not in opts:return None
    labels,vals=zip(*opts.values(),strict=True)
    pair=pack_row(k,r["Problem"],labels,vals,list(opts).index(label),"math","train")
    return pair[0] if pair else None


def sample(author,used):
    sig=program.source.exposure.signature;gram=SOURCE.overlap.trigrams
    blocked={sig(stem(s)) for s in used};reference={str(i):gram(stem(s)) for i,s in enumerate(used)}
    candidates={}
    for i in sorted(range(len(author)),key=lambda v:sha256(f"budget-transfer32/{v}".encode()).digest()):
        k=f"mathqa:train:{i}";s=author[i]["Problem"]
        if sig(s) in blocked:continue
        q=question(author,k)
        if q:candidates[k]=(q,gram(s),sig(s))
        if len(candidates)==200:break
    near=SOURCE.overlap.nearest(reference,{k:v[1] for k,v in candidates.items()})
    kept=[];prior=[]
    for k,(q,g,masked) in candidates.items():
        if near[k][1]>=.85 or masked in blocked or any(len(g&h)/len(g|h)>=.85 for h in prior):continue
        kept.append(k);prior.append(g);blocked.add(masked)
        if len(kept)==32:break
    assert len(kept)==32
    return kept,max(near[k][1] for k in kept)


def bank_index(author,bank_ids):
    bank=[]
    for i in bank_ids:
        r=author[i];s=r["Problem"];ns=program.quantities(s)
        bank.append((i,len(ns),program.source.exposure.signature(s),r["linear_formula"],program.terms(s)))
    return bank,program.retrieval(bank)


def proposal(q,bank,index,tok):
    val,sim,con,count=program.propose(q,bank,index)
    text=r"\boxed{"+str(val)+"}" if confirm.accepted(val,sim,con) else None
    out=len(tok.encode(text,add_special_tokens=False).ids) if text else 0
    return dict(text=text,signals=[sim,con,float(np.log1p(count))],gen=out,
                total=out+len(tok.encode(q,add_special_tokens=False).ids))


def design(q,early,pr):
    return np.r_[prompt_features(q),early,pr["signals"],bool(pr["text"])]


def fit(rows):
    x=np.stack([r["x"] for r in rows]);y=[];weights=[]
    for r in rows:
        c=np.array(r["short"]);o=np.array(r["original"])
        # Correctness difference and both full arms' absolute billed costs on their native seeds.
        y.append(np.r_[c[:,0].mean(),(o[:,0]-c[:,0]).mean(),c[:,1:].ravel()/1024,o[:,1:].ravel()/1024])
        weights.append(r["weight"]/sum(s["weight"] for s in rows if s["group"]==r["group"]))
    weights=np.array(weights);weights/=weights.sum()
    y=np.array(y);scale=StandardScaler().fit(x,sample_weight=weights)
    x=np.clip(scale.transform(x),-4,4);heads=[]
    for j in range(5):
        ix=np.random.default_rng(9133+j).choice(len(rows),len(rows),replace=True,p=weights)
        reg=Ridge(alpha=16.).fit(x[ix],y[ix]);heads.append([reg.coef_.tolist(),reg.intercept_.tolist()])
    return dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),heads=heads)


def schedule(model,xs,probes,programs):
    x=np.clip((np.array(xs)-model["mean"])/model["scale"],-4,4)
    pred=np.mean([x@np.array(w).T+b for w,b in model["heads"]],axis=0)
    n=len(xs);p=np.zeros((n,3));p[:,0]=np.clip(pred[:,0],0,1);p[:,1]=np.clip(pred[:,0]+pred[:,1],0,1)
    p[:,2]=model["program_accuracy"]
    costs=np.empty((n,3,2,2))
    costs[:,0]=np.maximum(1,pred[:,2:6].reshape(n,2,2)*1024)
    costs[:,1]=np.maximum(1,pred[:,6:].reshape(n,2,2)*1024)
    costs[:,2]=np.array([[r["gen"],r["total"]] for r in programs])[:,None,:]
    for arm in (0,1):costs[:,arm,:,1]=np.maximum(costs[:,arm,:,1],costs[:,arm,:,0])
    full=costs[:,1].sum(axis=0)
    costs+=np.array(probes)[:,None,None,:]
    budget=full*np.array([model["budget_fraction"],1.])
    choices=np.array(list(product(*[[0,1,2] if r["text"] else [0,1] for r in programs])))
    i=np.arange(n);spend=costs[i,choices].sum(axis=1)
    # If even the cheapest mix exceeds a predicted constraint, minimize its worst relative overrun.
    excess=np.maximum(0,spend/budget-1).max(axis=(1,2))
    hits=p[i,choices].sum(axis=1)
    order=np.lexsort((spend[:,:,0].sum(axis=1),-hits,excess))
    take=choices[order[0]]
    return take,costs[i,take],dict(budget=budget.tolist(),expected_correct=float(hits[order[0]]),predicted_excess=float(excess[order[0]]))


def replay(model,rows):
    ordered=sorted(rows,key=lambda r:sha256(("budget-source-batch/"+r["id"]).encode()).digest())
    ca=np.zeros((2,3));orig=ca.copy();counts=[0,0,0];ref=orig.copy()
    for i in range(0,len(rows),BATCH):
        batch=ordered[i:i+BATCH];probe=np.array([r["probe"] for r in batch])
        acts,_,_=schedule(model,[r["x"] for r in batch],probe,[r["pr"] for r in batch])
        for row,a,bill in zip(batch,acts,probe,strict=True):
            paid=np.array(row[ACTIONS[a]],float)
            paid[:,1:]+=bill
            ca+=paid;orig+=row["original"];ref+=row["short"];counts[a]+=1
    return dict(n=len(rows),counts=counts,candidate=ca.tolist(),original=orig.tolist(),fixed_short=ref.tolist())


def run(root):
    split=root/ROOT/REL;common=split/"common-menu";pr=common/"program-check";out=pr/"prospective-budget32";out.mkdir(exist_ok=True)
    assert hash_file(MATHQA)==MATHQA_SHA
    with ZipFile(MATHQA) as f:
        author=json.loads(f.read("train.json"))
        used=[r["Problem"] for member in ("dev.json","test.json","challenge_test.json") for r in json.loads(f.read(member))]
    old=lines(split.parent/"prospective-math/cohort.jsonl");prior=read(pr/"REGISTRATION.json")["fresh"]
    rep=read(pr/"replication384/REGISTRATION.json")["pool"]
    seen_ids=prior+rep+[q["id"] for q in old];protected=[author[int(k.rsplit(":",1)[1])]["Problem"] for k in seen_ids]
    meta=read(split.parent/"prospective-math/REGISTRATION.json")
    for k,h in meta["comparison_files"].items():
        path=root/k
        if not path.exists():path=Path(k)
        assert hash_file(path)==h
        text=[q["question"] for q in lines(path)];used.extend(text)
        if "mmlu-blind-fusion-holdout-protocol/" in k:protected.extend(map(stem,text))
    orig_check=read(Path("research/stochastic_voc/budget-online-v1/checkpoints/original70.json"))
    used+=orig_check["training_questions"]+orig_check["validation_questions"]
    ids,nearest=sample(author,used+protected)
    assert set(ids).isdisjoint(seen_ids)
    protected.extend(author[int(k.rsplit(":",1)[1])]["Problem"] for k in ids)
    bank,excluded=clean_bank(author,protected);index=program.retrieval(bank)
    bank_ids=[i for i,*_ in bank];assert all(int(k.rsplit(":",1)[1]) not in set(bank_ids) for k in ids)
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    new=read(pr/"paired/AUDIT.json")["rows"];other=read(split/"source-q/alternatives/AUDIT.json")["rows"]["MathQA"]
    hint=read(common/"early-probe/AUDIT.json")["rows"];rows=[]
    for group,keys in (("stratified",sorted(new)),("earlier_development",sorted(other))):
        for k in keys:
            ref=question(author,k);q=ref["question"];sym=proposal(q,bank,index,tok);e=hint[k]
            if k in new:
                original=[new[k]["states"][str(s)]["original"] for s in SEEDS];short=[new[k]["states"][str(s)]["64.160"] for s in SEEDS]
                weight=20/8 if new[k]["group"]=="accepted" else 76/16
            else:
                original=[other[k][str(s)][2] for s in SEEDS];short=[other[k][str(s)][0] for s in SEEDS];weight=1.
            program_arm=[[int(grade_answer(sym["text"],ref["answer"],ref["grader"]).correct),sym["gen"],sym["total"]]]*2 if sym["text"] else None
            rows.append(dict(id=k,group=group,weight=weight,x=design(q,e["features"],sym).tolist(),pr=sym,probe=[e["gen"],e["total"]],
                             original=original,short=short,program=program_arm))
    # Historical large, disjoint program replication supplies a shrunk accuracy prior.
    replication=read(pr/"replication384/AUDIT.json")["counts"]["accepted"]
    prob=(1+replication["correct"])/(2+replication["n"])
    model=fit(rows);model.update(program_accuracy=prob,budget_fraction=.45)
    held={}
    for group in ("stratified","earlier_development"):
        partial=fit([r for r in rows if r["group"]!=group]);partial.update(program_accuracy=prob,budget_fraction=.45)
        held[group]=replay(partial,[r for r in rows if r["group"]==group])
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),source=MATHQA_SHA,ids=ids,nearest_prior=nearest,
        training_ids=[r["id"] for r in rows],paired=hash_file(pr/"paired/AUDIT.json"),earlier=hash_file(split/"source-q/alternatives/AUDIT.json"),
        probe=hash_file(common/"early-probe/AUDIT.json"),program_prior=hash_file(pr/"replication384/AUDIT.json"),seeds=list(SEEDS),
        scope="32 new uniform hash-selected five-option MathQA author-training questions, prospective development. 48 prior paired five-option questions now training, including previously exposed development 24. Costs full short/Original70 plus mandatory pre-answer letter probes, program optional. Fit paired accuracy and absolute costs, allocate batch of 8 using 45% predicted Original70 generation and 100% predicted total per seed; tie break cheapest. Price-free constrained expected-hit maximization. Compare full Original70, full candidate, and weighted same-action-count random permutations on measured arms with both actual per-seed costs matched. No formal test or second model."))
    frozen=register(out/"FROZEN.json",dict(registration=reg,model=model,program_bank_ids=bank_ids,excluded=excluded,source_hash=MATHQA_SHA))
    atomic(out/"HELD_SOURCE.json",dict(frozen=frozen,held=held))
    print(frozen,len(bank),nearest,held)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
