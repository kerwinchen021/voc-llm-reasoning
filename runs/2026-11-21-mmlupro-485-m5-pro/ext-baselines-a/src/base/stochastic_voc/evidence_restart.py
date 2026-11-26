"""Evaluate conservative answer recovery and bounded independent restart."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import random
import re
from time import perf_counter, time

import numpy as np

from stochastic_voc import continuation_gate as gate
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.matched_randomness_online import BATCH
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted_online import checkpoint
from stochastic_voc.verify_gate_bridge import verify_inputs
from stochastic_voc.verify_grounded_answer import check_grounded
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, settings
from voc_controller.state import State


JOB="evidence-restart-v24"
ROOT=Path("research/stochastic_voc")/JOB
ARCHIVE=Path("outputs/stochastic-continuation-gate-v21-development-metal")
ARCHIVE_PLAN=gate.ROOT/"development"/"REGISTRATION.json"
FROZEN=ROOT/"FROZEN.json"
DEV_ARMS=("original70","v58","greedy","evidence20","evidence0")
TEST_ARMS=("original70","v58","candidate")
PARAMETERS={"greedy":(0.,False),"evidence20":(.20,True),"evidence0":(0.,True)}
TEST_SEEDS=(100307,100313)
FIRST_CAP=384
RESTART_PRELUDE=256
RESTART_ANSWER=256
LEAD=r"\boxed{"
NUMBER=r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
UNITS={"inch","foot","feet","yard","mile","meter","kilometer","centimeter","minute","second",
       "hour","day","week","year","month","dollar","cent","pound","kilogram","gram","liter"}
UNIT_BOX=re.compile(r"\\boxed\s*\{\s*("+NUMBER+r")\s*\\(?:text|mathrm)\s*\{\s*([a-z]+)\s*\}\s*\}",
                    re.IGNORECASE)
TERMINAL=re.compile(r"(?im)^\s*\**\s*(?:final answer\s*:|the (?:final )?answer is)\s*\**\s*\$?\s*("+NUMBER+
                    r")(?:\s+([a-z]+))?\s*\$?[.!]?\s*\**\s*$")


def unit(word):
    w=word.casefold()
    if w=="feet":
        return "foot"
    if w=="inches":
        return "inch"
    return w.removesuffix("s")


def consented_scalar(question,text,finish):
    """Use a fully expressed scalar only when format and requested unit agree."""
    tail=question.split("?")[-2] if "?" in question else ""
    requested={unit(w) for w in re.findall(r"[A-Za-z]+", re.split(r"[.!]\s+",tail)[-1])
               if unit(w) in UNITS or w.casefold() in UNITS}
    matches=list(UNIT_BOX.finditer(text))
    if len(matches)==1 and not text[matches[0].end():].strip(" \n\t.$"):
        number,label=matches[0].groups()
        if requested=={unit(label)}:
            return LEAD+number+"}"
    if finish=="eos":
        terminals=list(TERMINAL.finditer(text.rstrip()))
        if len(terminals)==1 and not text[terminals[0].end():].strip():
            number,label=terminals[0].groups()
            if (label is None and not requested) or (label and requested=={unit(label)}):
                return LEAD+number+"}"
    return None


def interpret(problem,state,answer):
    text=answer["text"] if answer else state.text
    proof=check_grounded(problem.question,text)
    if proof:
        return proof["text"],"verify"
    direct=short.complete_box(text) or text
    if short.valid(direct):
        return direct,"stop"
    normalized=consented_scalar(problem.question,text,answer["finish_reason"] if answer else state.finish_reason)
    return (normalized,"normalize") if normalized else (text,"unresolved")


def decode(backend,batch,states,temp,cap,phase):
    ids=[i for i,s in enumerate(states) if s.finish_reason!="eos"]
    opts=replace(backend.sampling,temperature=temp)
    prompts={i:short.complete_state_input(backend,states[i]) for i in ids}
    requests=[(prompts[i],cap,derived_seed(batch[i][1],batch[i][0].id,phase),opts) for i in ids]
    data=dict(zip(ids,backend.generate_to_box(requests),strict=True))
    return [asdict(data[i]) if i in data else None for i in range(len(batch))]


def candidate(backend,router,batch,states,answers,arm):
    temp,guarded=PARAMETERS[arm]
    rows=[]
    for (p,seed),s,a in zip(batch,states,answers,strict=True):
        text,action=interpret(p,s,a)
        rows.append(dict(id=p.id,seed=seed,problem_id=p.id,accepted=text,route=action,
            state=s.to_dict(),answer=a,bounded_restart=None,repair=None,restart=None,fallback=None,
            ledger=dict(prefix=len(s.reasoning),answer=len(a["token_ids"]) if a else 0,
                        bounded_restart=0,repair=0,restart=0,fallback=0)))
    unresolved=[i for i,r in enumerate(rows) if not short.valid(r["accepted"])]
    if guarded and unresolved:
        own=[(batch[i][0],derived_seed(batch[i][1],batch[i][0].id,JOB+"-restart")) for i in unresolved]
        retry_states=checkpoint(backend,own,RESTART_PRELUDE)
        retry_answers=decode(backend,own,retry_states,.20,RESTART_ANSWER,JOB+"-restart-answer")
        for i,s,a in zip(unresolved,retry_states,retry_answers,strict=True):
            r=rows[i]
            text,route=interpret(batch[i][0],s,a)
            r["bounded_restart"]=dict(state=s.to_dict(),answer=a)
            r["ledger"]["bounded_restart"]=len(s.reasoning)+(len(a["token_ids"]) if a else 0)
            if route!="unresolved":
                r.update(accepted=text,route="bounded_restart")
    leftover=[i for i in unresolved if not short.valid(rows[i]["accepted"]) and answers[i]]
    if leftover:
        opts=replace(backend.sampling,temperature=temp)
        nudge=backend.encode("\n\nFinal numerical answer: "+LEAD)
        requests=[]
        for i in leftover:
            p,seed=batch[i]
            a=answers[i]
            tokens=a["token_ids"][:-1] if a["finish_reason"]=="eos" else a["token_ids"]
            requests.append((short.complete_state_input(backend,states[i])+tokens+nudge,short.REPAIR,
                             derived_seed(seed,p.id,short.JOB+"-repair"),opts))
        for i,g in zip(leftover,backend.generate_to_box(requests,leading=LEAD),strict=True):
            r=rows[i]
            r["repair"]=asdict(g)
            r["ledger"]["repair"]=len(g.token_ids)
            result=short.complete_box(LEAD+g.text)
            if result:
                r.update(route="repair",accepted=result)
    retry=[i for i in unresolved if not short.valid(rows[i]["accepted"])]
    seeds=[(batch[i][0],derived_seed(batch[i][1],batch[i][0].id,short.JOB+"-fresh-restart")) for i in retry]
    gate.restarts(backend,router,rows,retry,seeds,"restart")
    remain=[i for i in retry if not short.valid(rows[i]["accepted"])]
    gate.restarts(backend,router,rows,remain,[batch[i] for i in remain],"fallback")
    for row,(p,_) in zip(rows,batch,strict=True):
        row.update(correct=short.score(p,row["accepted"]),output_tokens=sum(row["ledger"].values()))
    return rows


def register(dev):
    parent=verify_inputs(ARCHIVE_PLAN,digest(ARCHIVE_PLAN))
    dest=ROOT/("development" if dev else "mixed224")
    files=[gate.DEV_DATA] if dev else [ROOT.with_name(JOB+"-asdiv-slate")/"cohort96.jsonl",
                                      ROOT.with_name(JOB+"-gsm8k-slate")/"cohort128.jsonl"]
    rows=[r for f in files for r in read_jsonl(f)]
    ids=[r["id"] for r in rows]
    assert len(set(ids))==len(ids)==(128 if dev else 224)
    if not dev:
        assert not set(ids)&set(parent["ids"])
        assert all(x.startswith("asdiv:") for x in ids[:96]) and all(x.startswith("gsm8k:test:") for x in ids[96:])
    seeds=parent["seeds"] if dev else list(TEST_SEEDS)
    dest.mkdir(parents=True,exist_ok=False)
    cohort=dest/"cohort.jsonl"
    cohort.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    cfg=json.loads(ARCHIVE_PLAN.with_name("run.json").read_text())
    cfg.update(name=JOB,seeds=seeds)
    cfg["data"]["path"]=cohort.name
    write(dest/"run.json",cfg)
    write(dest/"controller.json",json.loads(ARCHIVE_PLAN.with_name("controller.json").read_text()))
    paths={x for x in parent["sha256"] if x.endswith(".py")}
    paths.update(map(str,(*files,cohort,dest/"run.json",dest/"controller.json",ARCHIVE_PLAN,
                         Path(parent["original"]["path"]),Path(__file__).resolve().relative_to(Path.cwd()))))
    if dev:
        paths.update(map(str,(ARCHIVE/"manifest.json",ARCHIVE/"batches.jsonl")))
    else:
        paths.update(map(str,(FROZEN,ROOT/"development"/"REGISTRATION.json",
                             *(file.with_name("EXPOSURE_AUDIT.json") for file in files))))
    write(dest/"REGISTRATION.json",dict(job=JOB,development=dev,created=utc(),ids=ids,seeds=seeds,
        original=parent["original"],arms=DEV_ARMS if dev else TEST_ARMS,
        fixed_native_cap=64,answer_cap=FIRST_CAP,bounded_restart_caps=[RESTART_PRELUDE,RESTART_ANSWER],
        estimate="On 128 development groups with two seeds select the highest accuracy among new arms with at least "
                 "half of the original generated-token spend saved. If none are feasible, select highest accuracy.",
        comparison="Independent ASDiv 96 and GSM8K 128; retain question pairing and report both strata.",
        frozen_weights=True,reserved_confirmation80_opened=False,
        sha256={k:digest(k) for k in sorted(paths)}))


def collect(reg,dest):
    plan=verify_inputs(reg,digest(reg))
    backend,router,problems=gate.backend_for(reg,plan)
    assert set(problems)==set(plan["ids"])
    dev=plan["development"]
    cache={}
    if dev:
        report=json.loads((ARCHIVE/"manifest.json").read_text())
        assert report["status"]=="complete" and report["states"]==256
        cache={(r["group"],r["seed"]):r for r in read_jsonl(ARCHIVE/"batches.jsonl")}
    locked=None if dev else json.loads(FROZEN.read_text())["arm"]
    dest.mkdir(parents=True,exist_ok=False)
    m=dict(status="running",errors=0,states=0,model=backend.metadata,
           registration_sha256=digest(reg),started=utc())
    write(dest/"manifest.json",m)
    phase=short.finalize.JOB+"-"+short.p13.JOB+"-v19-answer"
    deadline=time()+14400
    try:
        warm=backend.prepare("What is one plus two?")
        backend.generate_many([(warm,24,100327+i,True) for i in range(BATCH)])
        with (dest/"batches.jsonl").open("x") as f:
            for group,offset in enumerate(range(0,len(problems),BATCH)):
                ids=plan["ids"][offset:offset+BATCH]
                for seed in plan["seeds"]:
                    check_deadline(deadline)
                    pairs=[(problems[q],seed) for q in ids]
                    order=list(plan["arms"])
                    random.Random(derived_seed(seed,str(group),JOB+"-order")).shuffle(order)
                    archived=cache.get((group,seed))
                    if dev:
                        states=[State.from_dict(r) for r in archived["states"]]
                        old=archived["arms"]["stop64"]["rows"]
                        by_temp={.20:[r.get("initial") or r.get("answer") for r in old],
                                 0.:decode(backend,pairs,states,0.,FIRST_CAP,phase)}
                    arms={}
                    for arm in order:
                        start=perf_counter()
                        if arm=="original70":
                            rows=archived["arms"][arm]["rows"] if dev else short.original(backend,router,pairs)
                        elif arm=="v58":
                            rows=old if dev else short.candidate(backend,router,pairs,"early64-384")
                        elif dev:
                            rows=candidate(backend,router,pairs,states,by_temp[PARAMETERS[arm][0]],arm)
                        else:
                            states=checkpoint(backend,pairs,64)
                            current=decode(backend,pairs,states,PARAMETERS[locked][0],FIRST_CAP,phase)
                            rows=candidate(backend,router,pairs,states,current,locked)
                        arms[arm]=dict(rows=rows,wall=None if dev else perf_counter()-start)
                    append(f,dict(group=group,seed=seed,order=order,arms=arms))
                    m["states"]+=BATCH
                    write(dest/"manifest.json",m)
                    print(json.dumps(dict(stage=reg.parent.name,states=m["states"])),flush=True)
        m["status"]="complete"
    except BaseException as e:
        m.update(status="interrupted",errors=1,error=f"{type(e).__name__}: {e}")
        raise
    finally:
        m["finished"]=utc()
        write(dest/"manifest.json",m)


def audit(reg,data):
    plan=verify_inputs(reg,digest(reg))
    dev=plan["development"]
    arms=plan["arms"]
    m=json.loads((data/"manifest.json").read_text())
    assert m["status"]=="complete" and not m["errors"] and m["registration_sha256"]==digest(reg)
    cfg,_=settings(reg.with_name("controller.json"))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    blocks={}
    routes={a:Counter() for a in arms}
    ledgers={a:Counter() for a in arms}
    for b in read_jsonl(data/"batches.jsonl"):
        group,seed=b["group"],b["seed"]
        assert (group,seed) not in blocks and seed in plan["seeds"]
        ids=plan["ids"][group*BATCH:(group+1)*BATCH]
        block=[]
        for arm in arms:
            item=b["arms"][arm]
            rows=item["rows"]
            assert [r["problem_id"] for r in rows]==ids and all(r["seed"]==seed for r in rows)
            for r in rows:
                t=r["ledger"]
                assert sum(t.values())==r["output_tokens"] and r["output_tokens"]>0
                if "accepted" in r:
                    assert r["correct"]==short.score(bank[r["problem_id"]],r["accepted"])
                if "bounded_restart" in r:
                    assert t["prefix"]==len(r["state"]["reasoning"])<=64
                    assert t["answer"]==(len(r["answer"]["token_ids"]) if r["answer"] else 0) and t["answer"]<=FIRST_CAP
                    x=r["bounded_restart"]
                    assert t["bounded_restart"]==(len(x["state"]["reasoning"])+
                        (len(x["answer"]["token_ids"]) if x["answer"] else 0) if x else 0)
                routes[arm][r["route"]]+=1
                ledgers[arm].update(t)
            block.append([np.mean([r["correct"] for r in rows]),np.mean([r["output_tokens"] for r in rows]),
                         0. if dev else item["wall"]/BATCH])
        blocks[group,seed]=block
    assert len(blocks)*BATCH==m["states"]==len(bank)*len(plan["seeds"])
    matrix=np.asarray([[blocks[i,s] for s in plan["seeds"]] for i in range(len(bank)//BATCH)])
    raw=matrix.mean(axis=(0,1))
    result=dict(questions=len(bank),states=m["states"],seeds=plan["seeds"],model=m["model"],
       routes={a:dict(c) for a,c in routes.items()},stage_cost={a:dict(c) for a,c in ledgers.items()},
       endpoints={a:dict(zip(("accuracy","tokens","seconds"),raw[i].tolist(),strict=True)) for i,a in enumerate(arms)},
       hashes={str(p):digest(p) for p in (reg,data/"batches.jsonl",data/"manifest.json")})
    if dev:
        choices=list(range(2,len(arms)))
        affordable=[i for i in choices if raw[i,1]<=raw[0,1]*.5]
        j=max(affordable or choices,key=lambda i:(raw[i,0],-raw[i,1]))
        frozen=dict(arm=arms[j],temperature=PARAMETERS[arms[j]][0],bounded_restart=PARAMETERS[arms[j]][1],
                    development_ids=plan["ids"],metrics=result["endpoints"],met_budget_during_development=bool(affordable))
        write(FROZEN,frozen)
        result["selected"]=arms[j]
    else:
        result["selected"]=json.loads(FROZEN.read_text())["arm"]
        groups={"ASDiv":matrix[:12],"GSM8K":matrix[12:]}
        result["panels"]={k:paired(v,arms) for k,v in groups.items()}
        result["panels"]["combined"]=paired(matrix,arms,strata=(12,16))
    write(data/"AUDIT.json",result)
    print(json.dumps({k:result[k] for k in ("questions","selected","endpoints","panels") if k in result},indent=2))


def paired(values,arms,strata=None):
    averages=values.mean(axis=1)
    rng=np.random.default_rng(100333)
    if strata:
        a,b=strata
        ids=np.c_[rng.integers(a,size=(20000,a)),a+rng.integers(b,size=(20000,b))]
    else:
        ids=rng.integers(len(values),size=(20000,len(values)))
    boot=averages[ids].mean(axis=1)
    endpoint=averages.mean(axis=0)
    relative={}
    for x,y in ((1,0),(2,0),(2,1)):
        relative[f"{arms[x]}_vs_{arms[y]}"]=dict(
            accuracy_delta=float(endpoint[x,0]-endpoint[y,0]),
            accuracy_ci95=np.quantile(boot[:,x,0]-boot[:,y,0],[.025,.975]).tolist(),
            token_saving=float(1-endpoint[x,1]/endpoint[y,1]),
            saving_ci95=np.quantile(1-boot[:,x,1]/boot[:,y,1],[.025,.975]).tolist())
    return dict(questions=len(values)*BATCH,
        endpoints={a:dict(zip(("accuracy","tokens","seconds"),endpoint[i].tolist(),strict=True)) for i,a in enumerate(arms)},
        relative=relative,seed_accuracy=[dict(zip(arms,row.tolist(),strict=True)) for row in values.mean(axis=0)[:,:,0]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("register-dev","register-test","run","audit"))
    p.add_argument("--registration",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.mode.startswith("register-"):
        register(a.mode=="register-dev")
    elif a.mode=="run":
        collect(a.registration,a.output)
        audit(a.registration,a.output)
    else:
        audit(a.registration,a.output)
