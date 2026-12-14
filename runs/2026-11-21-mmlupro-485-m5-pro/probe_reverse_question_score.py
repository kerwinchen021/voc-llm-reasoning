"""Measure the likelihood of the same question under different supplied answer values."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx
import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
import portable_voc

WEIGHTS=(0.,.25,.5,1.,2.)


def measure(b,p):
    offered=options(p["question"]);question=b.encode(" "+stem(p["question"]).strip())
    assert len(question)>0
    contexts=[b.encode("Answer: "+v+"\nQuestion:") for v in offered]
    inputs=[ctx+question[:-1] for ctx in contexts];width=max(map(len,inputs))
    batch=[ids+[0]*(width-len(ids)) for ids in inputs]
    start=perf_counter()
    model=b.model;hidden=model.model(mx.array(batch))
    assert model.args.tie_word_embeddings
    targets=mx.array(question)
    totals=[];head=model.model.embed_tokens.as_linear
    # Limit temporary vocabulary logits, keeping the exact full-vocabulary log normalizer.
    for i,ctx in enumerate(contexts):
        acc=mx.array(0.,dtype=mx.float32)
        for j in range(0,len(question),32):
            count=min(32,len(question)-j);first=len(ctx)-1+j
            logits=head(hidden[i,first:first+count]).astype(mx.float32)
            token_ll=logits[mx.arange(count),targets[j:j+count]]-mx.logsumexp(logits,axis=-1)
            acc+=mx.sum(token_ll)
        totals.append(float(acc.item())/len(question))
    return dict(scores=totals,submitted=len(inputs)*width,unpadded_submitted=sum(map(len,inputs)),
                suffix_lengths=[len(b.encode(v+"}")) for v in offered],teacher_forced_tokens=len(offered)*len(question),
                seconds=perf_counter()-start)


def standard(scores):
    x=np.asarray(scores)
    return (x-x.mean())/max(.00001,x.std())


def summarize(bank,measurements,rows,weight):
    groups={}
    for qid,seed,initial,base_gen,base_total,ref_gen,ref_total,ref_hit in rows:
        r=measurements[qid];q=bank[qid];offered=options(q["question"])
        raw=initial["scores"]
        idx=int(np.argmax(standard(raw)+weight*standard(r["scores"])))
        hit=int(grade_answer(r"\boxed{"+offered[idx]+"}",q["answer"],q["grader"]).correct)
        extra=r["suffix_lengths"][idx] if idx!=initial["choice"] else 0
        s=groups.setdefault(str(seed),Counter())
        s.update(n=1,correct=hit,gen=base_gen+extra,total=base_total+extra+(r["submitted"] if weight else 0),
                 reranked=int(idx!=initial["choice"]),control_correct=ref_hit,control_gen=ref_gen,control_total=ref_total,
                 additional_seconds=r["seconds"] if weight else 0)
    return groups


def run(root,model_path):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,plan,_,_,binding=inputs(root,model_path);b,_,_=v60.gate.backend_for(REG,plan)
    base=root/PANELS[1]/"metal"/"FIRST_STATE_READOUT.json";r=read(base)
    assert r["model"]==binding["files"]
    out=root/"native-reverse-question-development";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json"
    registration=dict(model=r["model"],scores=portable_voc.hash_file(base),runner_sha256=portable_voc.hash_file(Path(__file__)),
        design="Author numerical values precede the question. Score only known question tokens. Normalize per-option average log likelihood across options, as for native forward scores. Choose nonnegative mixing weight on prior MMLU96 by worst-seed gain, then total correct, then lower submitted cost. Transfer to second exposed MMLU96 and ARC train. Charge all padded input work and additional changed suffix; no extra token output for teacher forcing.")
    if reg.exists():assert read(reg)==registration
    else:atomic(reg,registration)
    scored={};summary={}
    def load_cases(name,bank):
        directory=out/"readouts"/name;directory.mkdir(parents=True,exist_ok=True)
        data={}
        for row in bank.values():
            f=directory/(sha256(row["id"].encode()).hexdigest()[:24]+".json")
            if not f.exists():atomic(f,dict(id=row["id"],registration=portable_voc.hash_file(reg),**measure(b,row)))
            rec=read(f);assert rec["id"]==row["id"] and rec["registration"]==portable_voc.hash_file(reg)
            data[row["id"]]=rec
        scored[name]={f.name:portable_voc.hash_file(f) for f in directory.glob("*.json")}
        return data
    for name,study in zip(("old","fresh"),PANELS,strict=True):
        roster=root/study/"cohort.jsonl";assert portable_voc.hash_file(roster)==r[name]["roster_sha256"]
        bank={x["id"]:x for x in map(json.loads,roster.read_text().splitlines())}
        data=load_cases(name,bank);rows=[]
        for key,i in r[name]["cases"].items():
            qid,seed=key.rsplit("/",1);g=i["prefix_generated"]+i["generated"];sub=i["prefix_submitted"]+i["submitted"]
            rows.append((qid,int(seed),i,g,g+sub,i["original_gen"],i["original_gen"]+i["original_sub"],i["original_correct"]))
        if name=="old":
            train={str(w):summarize(bank,data,rows,w) for w in WEIGHTS}
            def criterion(w):
                ss=train[str(w)].values()
                return min(s["correct"]-s["control_correct"] for s in ss),sum(s["correct"] for s in ss),-sum(s["total"] for s in ss)
            weight=max((w for w in WEIGHTS if all(2*x["gen"]<=x["control_gen"] for x in train[str(w)].values())),key=criterion)
        summary[name]=dict(selected=summarize(bank,data,rows,weight),numeric_only=summarize(bank,data,rows,0),
                           reverse_top_correct=sum(int(grade_answer(r"\boxed{"+options(q["question"])[int(np.argmax(data[k]["scores"]))]+"}",q["answer"],q["grader"]).correct) for k,q in bank.items()))
    gate=root/"native-thinking-end-development";original=root/"arc-short-vote-development"
    ga=read(gate/"AUDIT.json");oa=read(original/"AUDIT.json");ds=root/"arc-author-train-numeric-development"
    for panel,src in read(ds/"AUDIT.json")["panels"].items():
        roster=ds/src["file"];assert portable_voc.hash_file(roster)==src["roster_sha256"]
        bank={x["id"]:x for x in map(json.loads,roster.read_text().splitlines())};data=load_cases(panel,bank);rows=[]
        for name,h in ga["receipts"].items():
            if not name.startswith(panel+"-"):continue
            early=checked_batch(gate/"batches"/name,h);ref=checked_batch(original/"batches"/name,oa["receipts"][name])
            for i,c in zip(early["rows"],ref["arms"]["original70"]["rows"],strict=True):
                assert i["id"]==c["problem_id"] and i["seed"]==c["seed"]
                rows.append((i["id"],i["seed"],i["readout"],i["gen"],i["gen"]+i["sub"],c["output_tokens"],
                             c["output_tokens"]+c["input_tokens_submitted"],int(c["correct"])))
        summary[panel]=dict(selected=summarize(bank,data,rows,weight),numeric_only=summarize(bank,data,rows,0),
                            reverse_top_correct=sum(int(grade_answer(r"\boxed{"+options(q["question"])[int(np.argmax(data[k]["scores"]))]+"}",q["answer"],q["grader"]).correct) for k,q in bank.items()))
    atomic(out/"AUDIT.json",dict(independent=False,train=train,selected_weight=weight,summary=summary,readout_hashes=scored,
                                registration_sha256=portable_voc.hash_file(reg),scope="Physical conditional-likelihood measurements and archived forward scores. Combined adaptive-policy timing is unmeasured."))
    print(weight,{k:{s:v["correct"] for s,v in x["selected"].items()} for k,x in summary.items()})


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
