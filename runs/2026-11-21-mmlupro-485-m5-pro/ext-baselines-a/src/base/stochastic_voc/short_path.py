"""Evaluate a bounded short correction before restarting the frozen Qwen3 reasoner."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
import re
from time import perf_counter, time

import numpy as np

from stochastic_voc import action_gate_online as p13
from stochastic_voc import verify_finalize_online as finalize
from stochastic_voc.adapter import FrozenQAdapter
from stochastic_voc.budget_online import check_deadline, utc
from stochastic_voc.data import digest, write
from stochastic_voc.matched_randomness_online import BATCH
from stochastic_voc.online import append
from stochastic_voc.verify_budgeted_online import checkpoint, standard_record
from stochastic_voc.verify_distill_online import valid
from stochastic_voc.verify_gate_bridge import ORIGINAL, verify_inputs
from stochastic_voc.verify_grounded_answer import check_grounded
from stochastic_voc.verify_tail_online import original_pass, restart_payload
from voc_baseline.grading import grade_answer
from voc_baseline.inference import Generation, derived_seed
from voc_controller.pipeline import read_jsonl


JOB = "bounded-short-repair-v20"
ROOT = Path("research/stochastic_voc") / JOB
DEV = ROOT / "development"
P13_REG = p13.ROOT / "REGISTRATION.json"
LOCAL = Path("work/short-path-mlx.py")
BOX_HEAD = re.compile(r"\\boxed\s*\{")
VARIANTS = {"early64-384": (64, 384), "early64-224": (64, 224), "early32-224": (32, 224)}
REPAIR = 64
NATIVE_TEMPERATURE = .20
CONTROLS = ("original70", "v19")
DEV_SEED = 98321
CONFIRM_SEEDS = (98411, 98429)


def complete_box(text):
    """Find the first complete, strictly numeric boxed answer."""
    for start in BOX_HEAD.finditer(text):
        depth = 1
        for i in range(start.end(), len(text)):
            ch = text[i]
            depth += (ch == "{") - (ch == "}")
            if depth == 0:
                candidate = text[start.start():i+1]
                if valid(candidate):
                    return candidate
                break
    return None


def cause(text, reason):
    boxes = list(BOX_HEAD.finditer(text))
    if boxes:
        suffix = text[boxes[-1].end():]
        return "unfinished_box" if not ("}" in suffix) else "non_numeric_box"
    return "capped_without_box" if reason == "length" else "ended_without_numeric_answer"


def complete_state_input(backend, state):
    thought = Generation(list(state.reasoning), state.text, state.finish_reason, 0.)
    return list(state.prompt + state.reasoning) + backend.finalization_suffix(thought)


def score(problem, text):
    return bool(grade_answer(text, problem.answer, problem.grader).correct)


def candidate(backend, old_router, batch, variant):
    prefix_cap, final_cap = VARIANTS[variant]
    states = checkpoint(backend, batch, prefix_cap)
    ids = [i for i,s in enumerate(states) if s.finish_reason!="eos"]
    sampling = replace(backend.sampling, temperature=NATIVE_TEMPERATURE)
    prompts = {i:complete_state_input(backend,states[i]) for i in ids}
    first_requests = [(prompts[i],final_cap,derived_seed(batch[i][1],batch[i][0].id,
                       finalize.JOB+"-"+p13.JOB+"-v19-answer"),sampling) for i in ids]
    initial = dict(zip(ids,backend.generate_to_box(first_requests),strict=True))
    output = []
    for i,(problem,seed) in enumerate(batch):
        s, g = states[i], initial.get(i)
        text = g.text if g else s.text
        predicted = complete_box(text) or text
        proof = check_grounded(problem.question, text)
        checked = proof["text"] if proof else predicted
        output.append(dict(problem_id=problem.id,seed=seed,route="verify" if proof else "stop",
            prefix=s.to_dict(), initial=asdict(g) if g else None,raw_text=text,accepted=checked,
            proof=proof, repair=None,restart=None,fallback=None,
            failure=None if valid(checked) else cause(text,g.finish_reason if g else s.finish_reason),
            ledger=dict(prefix=len(s.reasoning),first=len(g.token_ids) if g else 0,
                        repair=0,restart=0,fallback=0),first_input=len(prompts.get(i,[]))))
    repair_ids = [i for i in ids if output[i]["failure"]]
    lead = r"\boxed{"
    nudge = backend.encode("\n\nFinal numerical answer: "+lead)
    requests = []
    for i in repair_ids:
        problem,seed = batch[i]
        previous = list(initial[i].token_ids)
        if initial[i].finish_reason=="eos":
            previous.pop()
        requests.append((prompts[i]+previous+nudge,REPAIR,derived_seed(seed,problem.id,JOB+"-repair"),sampling))
    for i,g in zip(repair_ids,backend.generate_to_box(requests,leading=lead),strict=True):
        row = output[i]
        row["repair"] = asdict(g)
        row["ledger"]["repair"] = len(g.token_ids)
        proposal = complete_box(lead+g.text)
        if proposal is not None:
            row.update(accepted=proposal,route="repair")
    retry_ids = [i for i,r in enumerate(output) if not valid(r["accepted"])]
    retry_pairs = [(batch[i][0],derived_seed(batch[i][1],batch[i][0].id,JOB+"-fresh-restart")) for i in retry_ids]
    retry_states,retry_raw = original_pass(backend,old_router,retry_pairs,JOB+"-restart") if retry_ids else ([],{})
    fallback_ids = []
    for j,i in enumerate(retry_ids):
        row = output[i]
        r = restart_payload(retry_raw.get(j))
        row.update(route="restart",restart=dict(state=retry_states[j].to_dict(),raw=retry_raw.get(j)),accepted=r["text"])
        row["ledger"]["restart"] = len(retry_states[j].reasoning)+r["generated_tokens"]
        if not valid(r["text"]):
            fallback_ids.append(i)
    fallback_pairs = [batch[i] for i in fallback_ids]
    fallback_states,fallback_raw = original_pass(backend,old_router,fallback_pairs,JOB+"-fallback") if fallback_ids else ([],{})
    for j,i in enumerate(fallback_ids):
        r = restart_payload(fallback_raw.get(j))
        row = output[i]
        row.update(route="fallback",fallback=dict(state=fallback_states[j].to_dict(),raw=fallback_raw.get(j)),accepted=r["text"])
        row["ledger"]["fallback"] = len(fallback_states[j].reasoning)+r["generated_tokens"]
    for row,(problem,_) in zip(output,batch,strict=True):
        row.update(correct=score(problem,row["accepted"]),first_correct=score(problem,row["raw_text"]),
                   output_tokens=sum(row["ledger"].values()))
    return output


def original(backend, router, batch):
    states, rows = original_pass(backend,router,batch,"original")
    return [dict(standard_record(rows[i],s,"original70"),output_tokens=len(s.reasoning)+rows[i]["cost"]["generated_tokens"],
                 ledger=dict(prefix=len(s.reasoning),first=rows[i]["cost"]["generated_tokens"]),
                 original_state=s.to_dict(),raw=rows[i],route="original70",problem_id=s.problem_id,seed=s.prefix_seed)
            for i,s in enumerate(states)]


def v19(backend, router, batch):
    raw = p13.v19_path(backend,router,batch)
    states,first,proof,attempts,fallback = raw
    records = p13.grade_v19(raw,batch)
    for i,row in enumerate(records):
        r_state,r_raw = attempts.get(i,(None,None))
        ledger = dict(prefix=len(states[i].reasoning),first=first[i]["generated_tokens"],repair=0,
                      restart=len(r_state.reasoning)+restart_payload(r_raw)["generated_tokens"] if r_state else 0,
                      fallback=fallback[i]["full_generated_tokens"] if i in fallback else 0)
        assert sum(ledger.values())==row["full_output"]
        g = first[i]["generation"]
        failed = i in attempts
        row.update(output_tokens=row["full_output"],first_correct=row["before"],initial=g,ledger=ledger,
                   raw_text=first[i]["text"],first_state=states[i].to_dict(),proof=proof[i],
                   route="fallback" if i in fallback else "restart" if failed else "verify" if proof[i] else "stop",
                   failure=cause(first[i]["text"],g["finish_reason"] if g else states[i].finish_reason) if failed else None)
    return records


def register(target, data, seeds, arms, *, forecast=None, development=False):
    old = json.loads(P13_REG.read_text())
    config = json.loads(P13_REG.with_name("run.json").read_text())
    spec = json.loads(P13_REG.with_name("controller.json").read_text())
    ids = [r["id"] for r in read_jsonl(data)]
    assert len(set(ids))==len(ids) and len(ids)%BATCH==0
    if forecast is not None:
        assert not set(ids) & set(forecast["dev_ids"])
    target.mkdir(parents=True,exist_ok=False)
    local = target/"cohort.jsonl"
    local.write_bytes(data.read_bytes())
    config.update(name=target.name,seeds=list(seeds))
    config["data"]["path"]=local.name
    write(target/"run.json",config)
    write(target/"controller.json",spec)
    paths={p for p in old["sha256"] if p.endswith(".py")}
    paths.update(str(p) for p in (data,local,target/"run.json",target/"controller.json",
                P13_REG,ORIGINAL,LOCAL,Path("work/p12-mlx-backend.py"),Path("work/p12-matched-local.py"),
                Path("stochastic_voc/short_path.py")))
    if forecast is not None:
        paths.add(forecast["development_evidence"])
    plan=dict(job=JOB,created_utc=utc(),ids=ids,seeds=list(seeds),arms=list(arms),original=old["original"],
        variants=VARIANTS,repair_tokens=REPAIR,temperature=NATIVE_TEMPERATURE,dev_only=development,
        tuning="Select a candidate with no fewer development successes than v19 and Original70, lowest output wins. If none, allow a one-success deficit versus v19 and choose the lowest output. Otherwise maximize accuracy before cost.",
        experiment="True per-request first-numeric-box stopping. When no gradable answer follows a grounded arithmetic check, request up to 64 tokens of same-trace completion. Independent original70 RESTART remains available. Charge every actual generated token and blocking batch time.",
        forecast=forecast,weights_frozen=True,confirmation80_sealed=True,
        sha256={p:digest(p) for p in sorted(paths)})
    write(target/"REGISTRATION.json",plan)


def evaluate(reg,target):
    plan=verify_inputs(reg,digest(reg))
    router = FrozenQAdapter(plan["original"]["path"],expected_sha256=plan["original"]["sha256"])
    local_spec=spec_from_file_location("previous_metal","work/p12-matched-local.py")
    local=module_from_spec(local_spec)
    local_spec.loader.exec_module(local)
    custom_spec=spec_from_file_location("short_path_metal",LOCAL)
    custom=module_from_spec(custom_spec)
    custom_spec.loader.exec_module(custom)
    from voc_baseline.data import load_problems
    from voc_baseline.grading import ensure_graders
    from voc_controller.pipeline import settings
    cfg,_=settings(reg.with_name("controller.json"))
    bank,_=load_problems(cfg.data)
    ensure_graders({p.grader for p in bank})
    backend=custom.EarlyStopBackend(cfg.sampling)
    base=router.artifact["collection_manifest"]["model"]
    assert all(base[k]==backend.metadata[k] for k in local.FIELDS)
    with (custom.base.ROOT/"model.safetensors").open("rb") as f:
        from hashlib import file_digest
        assert file_digest(f,"sha256").hexdigest()==custom.base.WEIGHT_SHA256
    bank={p.id:p for p in bank}
    assert set(bank)==set(plan["ids"])
    target.mkdir(parents=True,exist_ok=False)
    manifest=dict(status="running",errors=0,completed_states=0,model=backend.metadata,
                  registration_sha256=digest(reg),started_utc=utc())
    write(target/"manifest.json",manifest)
    deadline=time()+7200
    try:
        warm=backend.prepare("What is one plus two?")
        backend.generate_many([(warm,32,98471+i,True) for i in range(BATCH)])
        with (target/"batches.jsonl").open("x") as data_out:
            for group,start in enumerate(range(0,len(plan["ids"]),BATCH)):
                ids=plan["ids"][start:start+BATCH]
                for seed in plan["seeds"]:
                    check_deadline(deadline)
                    pairs=[(bank[k],seed) for k in ids]
                    order=list(plan["arms"])
                    random.Random(derived_seed(seed,str(group),JOB+"-order")).shuffle(order)
                    arms={}
                    for name in order:
                        tick=perf_counter()
                        rows=original(backend,router,pairs) if name=="original70" else (
                            v19(backend,router,pairs) if name=="v19" else candidate(backend,router,pairs,name))
                        arms[name]=dict(wall_seconds=perf_counter()-tick,rows=rows)
                    append(data_out,dict(group=group,seed=seed,order=order,arms=arms))
                    manifest["completed_states"]+=len(ids)
                    write(target/"manifest.json",manifest)
                    print(json.dumps(dict(job=reg.parent.name,completed_states=manifest["completed_states"])),flush=True)
        manifest["status"]="complete"
    except BaseException as exc:
        manifest.update(status="interrupted",errors=1,failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"]=utc()
        write(target/"manifest.json",manifest)


def audit(reg, raw):
    plan=verify_inputs(reg,digest(reg))
    manifest=json.loads((raw/"manifest.json").read_text())
    assert manifest["status"]=="complete" and manifest["errors"]==0 and manifest["registration_sha256"]==digest(reg)
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings
    cfg,_=settings(reg.with_name("controller.json"))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    rows=read_jsonl(raw/"batches.jsonl")
    assert len(rows)*BATCH==len(plan["ids"])*len(plan["seeds"])==manifest["completed_states"]
    arms=plan["arms"]
    index={name:i for i,name in enumerate(arms)}
    results={}
    totals={name:Counter() for name in arms}
    failure={name:Counter() for name in arms}
    route={name:Counter() for name in arms}
    params=plan["forecast"]
    predict_cost=[]
    for batch in rows:
        group,seed=batch["group"],batch["seed"]
        ids=plan["ids"][group*BATCH:(group+1)*BATCH]
        assert (group,seed) not in results
        block=[]
        for name in arms:
            values=batch["arms"][name]
            picked=values["rows"]
            assert [r["problem_id"] for r in picked]==ids and all(r["seed"]==seed for r in picked)
            for r in picked:
                assert sum(r["ledger"].values())==r["output_tokens"] and r["output_tokens"]>0
                totals[name].update({k:int(v) for k,v in r["ledger"].items()})
                route[name][r["route"]]+=1
                if r.get("failure"):
                    failure[name][r["failure"]]+=1
                if name in VARIANTS:
                    assert r["correct"]==score(bank[r["problem_id"]],r["accepted"])
                    assert r["ledger"]["first"] <= VARIANTS[name][1] and r["ledger"]["repair"]<=REPAIR
                    if params:
                        x=feature_vector(bank[r["problem_id"]].question)
                        pred=max(1.,float(np.r_[1.,(x-params["mean"])/params["scale"]]@params["beta"]))
                        predict_cost.append((pred,r["output_tokens"]))
            block.append([np.mean([r["correct"] for r in picked]),np.mean([r["output_tokens"] for r in picked]),
                          values["wall_seconds"]/BATCH])
        results[group,seed]=block
    matrix=np.asarray([[results[i,s] for s in plan["seeds"]] for i in range(len(plan["ids"])//BATCH)])
    means=matrix.mean(axis=(0,1))
    resample=np.random.default_rng(98543).integers(len(matrix),size=(20000,len(matrix)))
    boot=matrix.mean(axis=1)[resample].mean(axis=1)
    base_id=index["original70"]
    metrics={}
    for name,i in index.items():
        a,t,w=means[i]
        accuracy=boot[:,i,0]-boot[:,base_id,0]
        saving=1-boot[:,i,1]/boot[:,base_id,1]
        metrics[name]=dict(accuracy=a,output_tokens=t,wall_seconds=w,accuracy_delta=a-means[base_id,0],
            saving=1-t/means[base_id,1],accuracy_ci95=np.quantile(accuracy,[.025,.975]).tolist(),
            saving_ci95=np.quantile(saving,[.025,.975]).tolist())
    costs={}
    if predict_cost:
        pred,actual=np.asarray(predict_cost).T
        costs=dict(wape=float(np.abs(pred-actual).sum()/actual.sum()),mean=float(pred.mean()),actual=float(actual.mean()))
    result=dict(questions=len(plan["ids"]),seeds=plan["seeds"],model=manifest["model"],metrics=metrics,
        stage_tokens={k:dict(v) for k,v in totals.items()},route={k:dict(v) for k,v in route.items()},
        failures={k:dict(v) for k,v in failure.items()},predicted_cost=costs,
        seed_accuracy={str(s):dict(zip(arms,matrix[:,j,:,0].mean(axis=0).tolist(),strict=True))
                       for j,s in enumerate(plan["seeds"])},
        hashes={str(f):digest(f) for f in (reg,raw/"batches.jsonl",raw/"manifest.json")})
    write(raw/"AUDIT.json",result)
    return result


def feature_vector(question):
    return np.asarray([np.log1p(len(question)), np.log1p(len(re.findall(r"\d+(?:\.\d+)?",question)))])


def freeze(raw):
    p=raw/"AUDIT.json"
    d=json.loads(p.read_text())
    scores=d["metrics"]
    cfg=json.loads((DEV/"REGISTRATION.json").read_text())
    baseline,short=scores["original70"]["accuracy"],scores["v19"]["accuracy"]
    passing=[a for a in VARIANTS if scores[a]["accuracy"]>=short and scores[a]["accuracy"]>=baseline+.001]
    near=[a for a in VARIANTS if scores[a]["accuracy"]>=short-1/d["questions"]-1e-9]
    winner=(min(passing or near,key=lambda a:(scores[a]["output_tokens"],-scores[a]["accuracy"])) if (passing or near)
            else max(VARIANTS,key=lambda a:(scores[a]["accuracy"],-scores[a]["output_tokens"])))
    questions={r["id"]:r["question"] for r in read_jsonl(DEV/"cohort.jsonl")}
    rows=[r for block in read_jsonl(raw/"batches.jsonl") for r in block["arms"][winner]["rows"]]
    x=np.asarray([feature_vector(questions[r["problem_id"]]) for r in rows])
    actual=np.asarray([r["output_tokens"] for r in rows])
    mean=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-6)
    design=np.c_[np.ones(len(x)),(x-mean)/scale]
    beta=np.linalg.solve(design.T@design+np.diag([0,12,12]),design.T@actual)
    obj=dict(winner=winner,mean=mean.tolist(),scale=scale.tolist(),beta=beta.tolist(),dev_ids=cfg["ids"],
             development_evidence=str(p),development_sha=digest(p),selection_met_development_target=bool(passing))
    write(ROOT/"FROZEN.json",obj)
    print(json.dumps(dict(winner=winner,development_target=bool(passing),metrics=scores[winner])))


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["register-dev","start","audit","freeze","register-eval"])
    cli.add_argument("--registry",type=Path)
    cli.add_argument("--data",type=Path)
    cli.add_argument("--output",type=Path)
    a=cli.parse_args()
    if a.mode=="register-dev":
        register(DEV,a.data,[DEV_SEED],[*CONTROLS,*VARIANTS],development=True)
    elif a.mode=="register-eval":
        f=json.loads((ROOT/"FROZEN.json").read_text())
        register(a.registry,a.data,CONFIRM_SEEDS,[*CONTROLS,f["winner"]],forecast=f)
    elif a.mode=="start":
        evaluate(a.registry,a.output)
        audit(a.registry,a.output)
    elif a.mode=="audit":
        audit(a.registry,a.output)
    else:
        freeze(a.output)
