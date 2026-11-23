"""Learn an option-level short-draft score, then combine independent same-seed draws."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from tokenizers import Tokenizer

from fit_action_training_phase1 import folds
from fit_first_state_evidence import features as literals
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
import portable_voc

PRIOR=(2.,10.,50.)


def features(question,draw):
    offered=options(question);n=len(offered);rr=draw["readout"]
    chosen=np.array([v==draw["value"] for v in offered],float)
    literal=literals(question,draw["draft"],offered)
    if rr:
        score=np.array(rr["scores"])
        assert score.argmax()==rr["choice"]==chosen.argmax()
        centered=score-score.mean()
        rank=(score[:,None]>score[None,:]).mean(axis=1)
    else:
        centered=rank=np.zeros(n)
    x=np.column_stack([chosen*(rr is None),chosen*(rr is not None),centered,rank,literal])
    return x-x.mean(axis=0)


def make_row(q,seed,draws,control,tokenizer):
    offered=options(q["question"]);hits=[grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct for v in offered]
    assert sum(hits)==1 and all(d["id"]==q["id"] for d in draws)
    return dict(id=q["id"],seed=seed,offered=offered,target=hits.index(True),draws=draws,
                x=[features(q["question"],d) for d in draws],control=control,
                lengths=[len(tokenizer.encode(v+"}",add_special_tokens=False).ids) for v in offered])


def sources(root,tokenizer):
    study=root/"first-short-transfer-development";archive=read(study/"AUDIT.json")
    reg=read(study/"REGISTRATION.json");sources={};hashes={}
    for section,folder in zip(("old","fresh"),PANELS,strict=True):
        ro=root/folder/"cohort.jsonl";m=root/folder/"metal/manifest.json"
        assert portable_voc.hash_file(ro)==reg["sources"][section]["roster"]
        assert portable_voc.hash_file(m)==reg["sources"][section]["manifest"]
        q={x["id"]:x for x in map(json.loads,ro.read_text().splitlines())}
        rows=[]
        for file,h in archive["receipts"][section].items():
            short=checked_batch(study/section/file,h)
            full=checked_batch(root/folder/"metal/batches"/file,read(m)["receipts"][file])
            assert portable_voc.hash_file(root/folder/"metal/batches"/file)==short["original_sha"]
            for i,d,c in zip(short["ids"],short["draws"],full["arms"]["original70"]["rows"],strict=True):
                assert i==c["problem_id"] and c["seed"]==short["seed"]
                rows.append(make_row(q[i],short["seed"],[d],c,tokenizer))
        sources[section]=rows
    hashes["mmlu"]=portable_voc.hash_file(study/"AUDIT.json")
    arc=root/"arc-short-vote-development";audit=read(arc/"AUDIT.json");hashes["arc"]=portable_voc.hash_file(arc/"AUDIT.json")
    ds=root/"arc-author-train-numeric-development"
    for section,info in read(ds/"AUDIT.json")["panels"].items():
        ro=ds/info["file"];assert portable_voc.hash_file(ro)==info["roster_sha256"]
        q={x["id"]:x for x in map(json.loads,ro.read_text().splitlines())};rows=[]
        for f,h in audit["receipts"].items():
            if not f.startswith(section+"-"):continue
            b=checked_batch(arc/"batches"/f,h)
            for v,c in zip(b["arms"]["vote"]["rows"],b["arms"]["original70"]["rows"],strict=True):
                assert v["id"]==c["problem_id"] and v["seed"]==c["seed"]
                rows.append(make_row(q[v["id"]],v["seed"],v["draws"],c,tokenizer))
        sources[section]=rows
    return sources,hashes


def fit(rows,strength):
    # Question total weight one across its paired seeds. Each question softmax
    # uses only the offered options. No veracity signal enters the features.
    x=[r["x"][0] for r in rows];target=[r["target"] for r in rows]
    def loss(w):
        total=.5*strength*(w@w);grad=strength*w
        for a,y in zip(x,target,strict=True):
            logits=a@w;z=logsumexp(logits);p=np.exp(logits-z);p[y]-=1
            total+=.5*(z-logits[y]);grad=grad+.5*(p@a)
        return total,grad
    model=minimize(loss,np.zeros(x[0].shape[1]),jac=True,method="L-BFGS-B")
    assert model.success
    return model.x


def evaluate(rows,model,count):
    result={};cases={}
    for r in rows:
        ds=r["draws"][:count];matrix=np.mean(r["x"][:count],axis=0);scores=matrix@model
        top=int(scores.argmax());hit=int(top==r["target"])
        gen=sum(d["gen"] for d in ds)
        new_suffix=r["lengths"][top] if r["offered"][top] not in {d["value"] for d in ds} else 0
        gen+=new_suffix;sub=sum(d["sub"] for d in ds)
        ctrl=r["control"];stat=result.setdefault(str(r["seed"]),Counter())
        first=int(r["offered"][r["target"]]==ds[0]["value"])
        stat.update(n=1,correct=hit,generated=gen,total=gen+sub,preexisting_suffix_charge=new_suffix,
                    control_correct=int(ctrl["correct"]),control_gen=ctrl["output_tokens"],control_total=ctrl["output_tokens"]+ctrl["input_tokens_submitted"],
                    fixes=hit>first,losses=hit<first)
        cases[r["id"]+"/"+str(r["seed"])]=dict(choice=top,margin=float(np.sort(scores)[-1]-np.sort(scores)[-2]),hit=hit,gen=gen,total=gen+sub,draws=len(ds))
    return dict(by_seed=result,cases=cases)


def run(root):
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    src,hashes=sources(root,tokenizer);old=src["old"]
    ids=np.array(sorted({r["id"] for r in old}));group=dict(zip(ids,folds(ids,4,"short-evidence"),strict=True))
    trials=[]
    for strength in PRIOR:
        report=[]
        for k in range(4):
            model=fit([r for r in old if group[r["id"]]!=k],strength)
            report.append(evaluate([r for r in old if group[r["id"]]==k],model,1)["by_seed"])
        seeds={s:sum((v[s] for v in report),Counter()) for s in report[0]}
        rank=[min(r["correct"]-r["control_correct"] for r in seeds.values()),sum(r["correct"] for r in seeds.values()),-sum(r["total"] for r in seeds.values())]
        trials.append(dict(strength=strength,rank=rank,by_seed=seeds))
    winner=max(trials,key=lambda r:r["rank"]);w=fit(old,winner["strength"]);panels={}
    for section,rows in src.items():
        ns=(1,) if section in ("old","fresh") else (1,2,3)
        panels[section]={str(n):evaluate(rows,w,n) for n in ns}
    out=root/"first-short-transfer-development/OPTION_EVIDENCE.json"
    atomic(out,dict(independent=False,source=hashes,selected=winner,coef=w.tolist(),panels=panels,old_oof=trials,runner_sha=portable_voc.hash_file(Path(__file__)),
                    scope="Train on old MMLU32 first hidden drafts; no target labels for fitting. Average conditional option logits from at most the first one, two, or three same-seed ARC draws; third available only after original disagreement. Charge every prompt and emitted draw; conservatively charge a new numerical suffix if never emitted by the drafts. No full Q restart, no new inference or end-to-end timing."))
    for s,ps in panels.items():print(s,{k:[v["correct"] for v in p["by_seed"].values()] for k,p in ps.items()})


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
