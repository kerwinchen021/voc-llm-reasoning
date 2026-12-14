"""Acquire paid Original70 and two native-answer returns on disjoint new MathQA training questions."""
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import portable_voc
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import SOURCE
from reserve_next_author_numeric import MATHQA,MATHQA_SHA,numeric_options,pack_row
from run_common_menu_q import natural,outcome
from stage_sciq_numeric_training import stem
from stochastic_voc import mathqa_program_retrieval_development as program
from voc_baseline.data import Problem


def roster(study):
    with ZipFile(MATHQA) as z:author=json.loads(z.read("train.json"))
    prev=read(study/"REGISTRATION.json")
    result=read(study/"RESULT.json");assert result["registration"]==hash_file(study/"REGISTRATION.json")
    checkpoint=Path("research/stochastic_voc/budget-online-v1/checkpoints/original70.json")
    original=read(checkpoint)
    other=[stem(q) for tag in ("training_questions","validation_questions") for q in original[tag]]
    grams=SOURCE.overlap.trigrams
    prior={str(i):grams(q) for i,q in enumerate(other)}
    masked={program.source.exposure.signature(q) for q in other}
    bank={};strata={}
    for k in prev["fresh"]:
        row=author[int(k.rsplit(":",1)[1])]
        opts=numeric_options(row["options"]);labels,vs=zip(*opts.values(),strict=True)
        q,text=pack_row(k,row["Problem"],labels,vs,list(opts).index(row["correct"].strip().lower()),"math","train")
        bank[k]=q
        strata[k]="accepted" if result["rows"][k]["answer"] else "abstained"
    near=SOURCE.overlap.nearest(prior,{k:grams(stem(q["question"])) for k,q in bank.items()})
    kept={k for k,q in bank.items() if near[k][1]<.85 and program.source.exposure.signature(stem(q["question"])) not in masked}
    ordered=sorted(kept,key=lambda k:sha256(("paired-program-v1/"+k).encode()).digest())
    selected=[]
    for group,take in (("accepted",8),("abstained",16)):
        selected.extend([k for k in ordered if strata[k]==group][:take])
    assert len(set(selected))==24
    selected.sort(key=lambda k:sha256(("paired-program-batch/"+k).encode()).digest())
    return bank,strata,selected,dict(excluded=sorted(set(bank)-kept),eligible=dict(Counter(strata[k] for k in kept)),
        checkpoint_sha256=hash_file(checkpoint),highest_retained_overlap=max(near[k][1] for k in kept))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,orig,plan,_=bind(root)
    assert hash_file(MATHQA)==MATHQA_SHA
    study=root/ROOT/REL/"common-menu/program-check";out=study/"paired";out.mkdir(exist_ok=True)
    bank,strata,ids,screen=roster(study)
    program_rows=read(study/"RESULT.json")["rows"]
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),native_runner=hash_file(Path(natural.__code__.co_filename)),
        original_runner=hash_file(Path(baseline.__code__.co_filename)),source=hash_file(study/"RESULT.json"),
        sample=ids,strata={k:strata[k] for k in ids},screen=screen,seeds=list(SEEDS),base_actions=["original","64.160","128.96"],
        scope="From the 96 fresh MathQA author-training questions, sample 8 accepted and 16 abstained without consulting program correctness or any action outcome. Original70 training+validation stem exact numeric-signature and 0.85 trigram exclusion. Counterbalance physical action order over six batches, mask gold. Matched returns for training and diagnostic estimates only."))
    b=None;receipts={};rows={};wall={}
    for i in range(0,24,8):
        qs=[bank[k] for k in ids[i:i+8]]
        for j,seed in enumerate(SEEDS):
            f=out/f"{i//8:03d}-{seed}.json";start=(i//8+j)%3;order=(["original","64.160","128.96"]*2)[start:start+3]
            if not f.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                hidden=[{k:q[k] for k in ("id","question","grader")} for q in qs]
                ps=[(Problem(q["id"],q["question"],"-987654321",q["grader"]),seed) for q in hidden]
                arms={}
                for name in order:
                    tick=perf_counter()
                    if name=="original":
                        data={r["problem_id"]:dict(action=3,raw=r) for r in baseline(b,orig,v60,ps)["rows"]}
                    else:
                        code=1 if name=="64.160" else 2
                        data=natural(b,[(q,code) for q in hidden],seed)
                    arms[name]=dict(rows=data,seconds=perf_counter()-tick)
                atomic(f,dict(registration=seal,order=order,arms=arms))
            raw=read(f);assert raw["registration"]==seal and raw["order"]==order;receipts[f.name]=hash_file(f)
            for name,arm in raw["arms"].items():
                key=f"{name}/{seed}";wall[key]=wall.get(key,0.)+arm["seconds"]
                assert set(arm["rows"])=={q["id"] for q in qs}
                for q in qs:
                    k=q["id"];row=rows.setdefault(k,dict(group=strata[k],question=q["question"],states={}))
                    state=row["states"].setdefault(str(seed),{});state[name]=outcome(q,arm["rows"][k])
                    pr=program_rows[k]
                    if pr["answer"]:state["program"]=[pr["correct"],pr["gen"],pr["gen"]+pr["question_tokens"]]
            print(f.name,flush=True)
    summary={}
    for group in ("accepted","abstained"):
        subset=[q for q in rows.values() if q["group"]==group];summary[group]={}
        for seed in map(str,SEEDS):
            summary[group][seed]={a:np.sum([q["states"][seed][a] for q in subset],axis=0).tolist() for a in subset[0]["states"][seed]}
    atomic(out/"AUDIT.json",dict(registration=seal,receipts=receipts,rows=rows,by_stratum=summary,wall=wall,
        scope="24 training questions, nonuniform sampling. Raw within-stratum totals, correct/generated/complete total. Model arms are complete runs. Program count includes canonical output and query tokens on CPU."))
    print(summary)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
