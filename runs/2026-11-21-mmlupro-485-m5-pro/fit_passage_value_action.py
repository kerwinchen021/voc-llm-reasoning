"""Try an extractive cheap action only when an offered value appears in source prose."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression

from fit_first_state_evidence import mentions
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import options
from probe_balanced_option_letters import load
from voc_baseline.grading import grade_answer,numeric_value
import portable_voc

WORDS=re.compile(r"[a-z]+",re.I)
SPLIT=re.compile(r"(?<!\d)[.!?](?=\s)|(?<=\d)[.!?](?=\s+[A-Z])|[\n]+")
EXTRA_STOP={"answer","question","passage","numerical","value","according","text","following","given","express"}
PRICES=(.50,.60,.70,.80,.90,.95,1.)


def words(s):
    return {w for w in WORDS.findall(s.lower()) if w not in ENGLISH_STOP_WORDS and w not in EXTRA_STOP and len(w)>1}


def design(question):
    clean=re.sub(r"\s+Express the answer in [^.]{1,50}\.\s*$","",stem(question)).strip()
    parts=[s.strip() for s in SPLIT.split(clean) if s.strip()]
    if len(parts)<2:return None
    query=words(parts[-1]);passage=parts[:-1]
    if not query:return None
    offered=options(question);vals=[numeric_value(v) for v in offered]
    counts=Counter();rows=np.zeros((len(vals),7))
    for i,s in enumerate(passage):
        matching={v for v,_,_ in mentions(s)}.intersection(vals)
        if not matching:continue
        text=words(s);both=query & text
        overlap=len(both)/len(query)
        jaccard=len(both)/max(1,len(text|query))
        adj=words(" ".join(passage[max(0,i-1):i+2]))
        around=len(adj&query)/len(query)
        for value in matching:
            k=vals.index(value);counts[k]+=1
            rows[k]=np.maximum(rows[k],[1,overlap,jaccard,around,1/len(matching),(i+1)/len(passage),0])
    if not counts:return None
    for k,count in counts.items():rows[k,-1]=np.log1p(count)
    return rows


def hit(question):
    offered=options(question["question"])
    result=[int(grade_answer(r"\boxed{"+v+"}",question["answer"],question["grader"]).correct) for v in offered]
    assert sum(result)==1
    return result


def fit(data,ids):
    xs=[];ys=[];weights=[]
    for k in ids:
        x,target,_=data[k]
        if x is None:continue
        legal=x[:,0]>0; xs.extend(x[legal]);ys.extend(np.asarray(target)[legal]);weights.extend([1/legal.sum()]*int(legal.sum()))
    if len(set(ys))<2:raise ValueError("No matched positive/negative training evidence")
    reg=LogisticRegression(C=1.,max_iter=500).fit(xs,ys,sample_weight=weights)
    return dict(coef=reg.coef_[0].tolist(),bias=reg.intercept_[0])


def choose(x,model,threshold):
    if x is None:return None
    legal=np.flatnonzero(x[:,0])
    logit=x[legal]@model["coef"]+model["bias"]
    top=legal[np.argmax(logit)]
    if sum(np.isclose(logit,logit.max()))!=1:return None
    p=1/(1+np.exp(-logit.max()))
    return int(top) if p>=threshold else None


def evaluate(ledger,data,decisions,subset=None):
    result={}
    for (qid,seed),(short,control) in ledger.items():
        if subset is not None and qid not in subset:continue
        chosen=decisions[qid];adopt=chosen is not None
        r=result.setdefault(seed,Counter())
        h,g,s=(data[qid][1][chosen],0,0) if adopt else short
        r.update(n=1,correct=h,generated=g,total=s+g,adopted=int(adopt),fixes=int(h>short[0]),losses=int(h<short[0]),
                 control_correct=control[0],control_generated=control[1],control_total=sum(control[1:]),short_correct=short[0])
    return result


def run(root):
    archive,hashes=load(root);out=root/"passage-value-action-development";out.mkdir(exist_ok=True)
    seal=out/"REGISTRATION.json"
    protocol=dict(method="Discard displayed options and unit instruction from source text, split off last sentence as question. Score only offered scalars explicitly appearing in earlier sentences using query word overlap, nearby words, uniqueness, position and frequency. Fit correctness on old MMLU96, OOF threshold selection strictly grouped by question. If abstaining replay native numeric readout at saved state. Other cohorts only evaluate. No independent tests used.", thresholds=PRICES,sources=hashes,runner=portable_voc.hash_file(Path(__file__)))
    protocol=json.loads(json.dumps(protocol))
    if seal.exists():assert json.loads(seal.read_text())==protocol
    else:atomic(seal,protocol)
    audit={};trial=[]
    for section,(ro,ledger) in archive.items():
        rows={p["id"]:p for p in map(json.loads,ro.read_text().splitlines())}
        start=perf_counter();data={}
        for k,p in rows.items():
            x=design(p["question"]);data[k]=(x,hit(p),p)
        # Time feature computation separately without gold access.
        start=perf_counter();features={k:design(p["question"]) for k,p in rows.items()};cpu=perf_counter()-start
        if section=="old":
            ordered=sorted(rows,key=lambda k:sha256(("passage-outer/"+k).encode()).digest())
            folds={k:i%5 for i,k in enumerate(ordered)}
            models={f:fit(data,[k for k in rows if folds[k]!=f]) for f in range(5)}
            for t in PRICES:
                decisions={k:choose(features[k],models[folds[k]],t) for k in rows}
                report=evaluate(ledger,data,decisions)
                rank=[min(r["correct"]-r["control_correct"] for r in report.values()),sum(r["correct"] for r in report.values()),-sum(r["total"] for r in report.values())]
                if all(2*r["generated"]<=r["control_generated"] for r in report.values()):trial.append(dict(threshold=t,rank=rank,by_seed=report))
            best=max(trial,key=lambda z:z["rank"]);model=fit(data,rows);threshold=best["threshold"]
        start=perf_counter();decisions={k:choose(features[k],model,threshold) for k in rows}
        cpu+=perf_counter()-start
        feasible={k for k,(x,_,_) in data.items() if x is not None}
        contained=sum(int(np.asarray(data[k][1])[data[k][0][:,0]>0].sum()>0) for k in feasible)
        audit[section]=dict(by_seed=evaluate(ledger,data,decisions),ids=len(rows),source_with_offer=len(feasible),
                            gold_in_source_candidates=contained,cpu_seconds=cpu,decisions=decisions,roster=portable_voc.hash_file(ro))
    queued=root/"mmlu-next-action-training/cohort.jsonl";start=perf_counter()
    projected=[design(json.loads(line)["question"]) for line in queued.read_text().splitlines()]
    queue_coverage=dict(questions=len(projected),matches=sum(x is not None for x in projected),
                        admitted=sum(choose(x,model,threshold) is not None for x in projected),
                        roster=portable_voc.hash_file(queued),scope="Uses prompt text only. No labels, forecast of accuracy, or inference.")
    atomic(out/"AUDIT.json",dict(independent=False,model=model,threshold=threshold,old_oof_trials=trial,by_panel=audit,queued_unlabelled_coverage=queue_coverage,
         registration=portable_voc.hash_file(seal),scope="Deterministic CPU evidence action emits a displayed value without a language-model request. Charge all existing native-prefix and readout tokens when it abstains. CPU time is measured for extraction and decision only. End-to-end wall unmeasured. Old summary uses a full refit, OOF results are separately recorded."))
    print(threshold,[(panel,v["source_with_offer"],[(r["adopted"],r["correct"],r["fixes"],r["losses"]) for r in v["by_seed"].values()]) for panel,v in audit.items()],queue_coverage)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
