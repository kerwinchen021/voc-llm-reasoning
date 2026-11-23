"""Check a grounded short expression before committing to the source-fold Q action."""
from collections import Counter
from dataclasses import replace
import fcntl
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from fit_range_actions import sources
from fit_science_entry_q import learn
from fit_sciq_short_purchase import folds
from mmlupro_blind_option_vectors import atomic
from mmlupro_direct_expression_development import CAP,PROMPT,checked,operands_given,stem
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT,lines
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    src=root/ROOT;out=src/"range-training-mixed/expression";out.mkdir(exist_ok=True)
    word,q,plan,_=bind(root)
    train=sources(root);bank={v["id"]:v for f in (word.parent/"train.jsonl",word/"training.jsonl",out.parent/"training.jsonl") for v in lines(f)}
    eligible=[r for r in train if len(operands_given(r["question"]))>=2]
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),original=hash_file(Path(checked.__code__.co_filename)),
        baseline=hash_file(out.parent/"ABLATIONS.json"),q=q.sha256,cap=CAP,temperature=0,
        scope="Source only. Try existing 48-token expression if question has at least two distinct grounded operands; accept exact listed numerical result. Charge attempt even when it fails; pay full out-of-fold Q branch on failure. On acceptance also charge numeric suffix emission. One deterministic expression per eligible question shared across seed comparisons. Only transfer if hits at least match Q on both seeds and both generated costs decrease."))
    f=out/"RAW.json"
    if not f.exists():
        b,_,_=v60.gate.backend_for(REG,plan);sampling=replace(b.sampling,temperature=0.)
        raw={};elapsed=0.
        for start in range(0,len(eligible),8):
            batch=eligible[start:start+8]
            requests=[(b.prepare_control(PROMPT+stem(r["question"]))+b.encode("Expression: "),CAP,
                      derived_seed(103303,r["id"],"direct-exact-expression"),False,sampling) for r in batch]
            t=perf_counter();draws=b.generate_many(requests);elapsed+=perf_counter()-t
            for r,req,draw in zip(batch,requests,draws,strict=True):
                verdict=checked(r["question"],draw.text)
                emit=len(b.encode(verdict["value"]+"}")) if verdict else 0
                raw[r["id"]]=dict(text=draw.text,tokens=list(draw.token_ids),submitted=len(req[0]),emit=emit,verdict=verdict)
        atomic(f,dict(registration=reg,rows=raw,model_seconds=elapsed))
    receipt=read(f);raw=receipt["rows"];assert receipt["registration"]==reg and set(raw)=={r["id"] for r in eligible}
    split=folds(train,5);choice=np.zeros(len(train),int)
    for j in range(5):
        idx=[i for i,r in enumerate(train) if split[r["id"]]==j]
        choice[idx],_=learn([r for r in train if split[r["id"]]!=j],[train[i] for i in idx])
    fixed=np.array([r["outcomes"] for r in train])[np.arange(len(train)),:,choice,:]
    old=fixed.sum(axis=0);now=fixed.copy();accepted=0;correct=0
    for i,r in enumerate(train):
        k=r["id"]
        if k not in raw:continue
        e=raw[k];proof=checked(r["question"],e["text"]);assert proof==e["verdict"]
        g=len(e["tokens"])+e["emit"];tot=e["submitted"]+g
        if proof:
            hit=int(grade_answer(r"\boxed{"+proof["value"]+"}",bank[k]["answer"],bank[k]["grader"]).correct)
            accepted+=1;correct+=hit;now[i]=[hit,g,tot]
        else:
            now[i,:,1:]+=[g,tot]
    actual=now.sum(axis=0);assert old.tolist()==read(out.parent/"ABLATIONS.json")["configs"]["both"]["source_cv"]["actual"]
    coverage={}
    for panel,qs,*_ in panels(root,word).values():
        for v in qs:coverage.setdefault(panel,{})[v["id"]]=int(len(operands_given(v["question"]))>=2)
    report=dict(registration=reg,receipt=hash_file(f),training=170,eligible=len(eligible),forms=dict(Counter(r["form"] for r in eligible)),
        accepts=accepted,accepted_correct=correct,prior=old.tolist(),actual=actual.tolist(),
        visible_development_coverage={p:[sum(v.values()),len(v)] for p,v in coverage.items()},
        eligible_for_live=bool(np.all(actual[:,0]>=old[:,0]) and np.all(actual[:,1]<old[:,1])))
    atomic(out/"SOURCE_CV.json",report);print(report)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
