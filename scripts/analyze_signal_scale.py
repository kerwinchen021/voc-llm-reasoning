"""Validate causal seals before locally opening the development answers."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import CAPS, FINAL_CAP, sample_seed
from scripts.repeated_pilot_model import arrays
from scripts.run_repeated_pilot import prefix_hash, hidden_hash
from scripts.signal_scale_design import BANK, COUNTS, REPEATS, validate_bank
from scripts.signal_scale_model import decisions, metrics
from voc_controller.pipeline import read_jsonl, write_json


def audit_seals(rows,hidden,seals,manifest,model):
    size=manifest["config"]["batch_size"]
    require([s["offset"] for s in seals]==list(range(0,len(rows),size)),"Missing or duplicated decision seals")
    for seal in seals:
        start=seal["offset"];batch=rows[start:start+size];features=hidden[start:start+size]
        require(seal["role"]=="validation" and seal["ids"]==[r["id"] for r in batch],"Changed sealed roster")
        require(manifest["model_frozen_epoch"]<=seal["sealed_epoch"]<=min(r["outcomes_started_epoch"] for r in batch),"Decisions not sealed before outcomes")
        require(seal["model_sha256"]==manifest["model_sha256"],"Changed sealed model")
        require(seal["prefix_sha256"]==[r["prefix_sha256"] for r in batch],"Changed sealed prefix")
        require(seal["hidden_sha256"]==hidden_hash(features),"Changed hidden representations")
        expected=decisions(model,batch,features)
        require(expected["ids"]==seal["decisions"]["ids"],"Changed decision roster")
        require(set(expected["policies"])==set(seal["decisions"]["policies"]),"Changed policy menu")
        for name,pred in expected["policies"].items():
            old=seal["decisions"]["policies"][name]
            require(pred["choices"]==old["choices"],"Retrospectively changed decisions")
            for key in ("gain","tokens"):
                if key in pred:
                    require(np.allclose(pred[key],old[key],rtol=1e-6,atol=1e-7),"Changed sealed predictions")


def development_gate(model,validation,config):
    selected=validation["selected"];constant=validation["constant"];gate=config["gate"]
    checks=dict(training_gate=bool(model["training_gate_passed"]),
        validation_gain_mse=(1-selected["gain_mse"]/constant["gain_mse"])>=gate["minimum_validation_gain_mse_improvement"])
    for name in ("constant","fixed384"):
        ref=validation[name]
        checks[name+"_utility"]=selected["utility"]>ref["utility"]
        checks[name+"_tokens"]=selected["full_tokens"]<=(1-gate["minimum_validation_token_saving"])*ref["full_tokens"]
        checks[name+"_accuracy"]=selected["accuracy"]>=ref["accuracy"]-gate["maximum_validation_accuracy_drop"]
    return dict(passed=bool(all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                interpretation=gate["interpretation"])


def analyze(source,destination):
    import pyarrow.parquet as pq
    source,destination=Path(source),Path(destination)
    require(not (destination/"RESULTS.json").exists(),"Preserve original validation analysis")
    config=validate_bank();manifest=json.loads((source/"manifest.json").read_text())
    require(manifest["status"]=="complete" and manifest["fixture_only"] is False,"Refuse incomplete or fixture evidence")
    require(manifest["registered_sha256"]==digest(BANK/"manifest.json"),"Changed registration")
    require(manifest["model_sha256"]==digest(source/"model.json"),"Changed model")
    model=json.loads((source/"model.json").read_text())
    official=Path("outputs/pinned-gsm8k/train.parquet")
    require(digest(official)==config["official_train_sha256"],"Changed official source")
    questions=pq.read_table(official,columns=["question"]).to_pylist()
    roles,hiddens,cap_hits={}, {}, {};seen=set();nonaliased=0
    for role,n in COUNTS.items():
        for suffix,key in ((".jsonl","sha256"),("-hidden.npy","hidden_sha256"),("-seals.jsonl","seals_sha256")):
            require(digest(source/(role+suffix))==manifest[role+"_"+key],"Changed raw artifact")
        rows=read_jsonl(source/(role+".jsonl"));bank=read_jsonl(BANK/(role+".jsonl"))
        require(len(rows)==n and [r["id"] for r in rows]==[r["id"] for r in bank],"Incomplete or wrong roster")
        hidden=np.load(source/(role+"-hidden.npy"),allow_pickle=False)
        require(len(hidden)==n and np.isfinite(hidden).all(),"Invalid features")
        cap_hits[role]=0
        for row,b in zip(rows,bank,strict=True):
            require(row["id"] not in seen and row["question"]==b["question"],"Duplicate or changed question")
            seen.add(row["id"])
            require(questions[int(row["id"].split(":")[-1])]["question"]==row["question"],"Official question mismatch")
            require(prefix_hash(row)==row["prefix_sha256"] and 0<len(row["prefix_ids"])<=128,"Changed prefix")
            require(row["prefix_seed"]==sample_seed(row["id"],-1,128,"prefix"),"Changed prefix RNG")
            require(len(row["rollouts"])==REPEATS[role],"Wrong repeat count")
            for repeat,actions in enumerate(row["rollouts"]):
                require([a["cap"] for a in actions]==list(CAPS),"Missing action")
                for action in actions:
                    if action.get("aliased_stop"):
                        require(row["prefix_finish"]!="length","Invalid STOP alias")
                        for field in ("reason_ids","final_ids","final_text","full_generated_tokens"):
                            require(action[field]==actions[0][field],"Changed aliased STOP")
                    else:
                        nonaliased+=1
                        require(action["reason_seed"]==sample_seed(row["id"],repeat,action["cap"],"reason") and
                                action["final_seed"]==sample_seed(row["id"],repeat,action["cap"],"final"),"Changed action RNG")
                        cap_hits[role]+=action["final_finish"]=="length"
                    require(action["repeat"]==repeat and len(action["reason_ids"])<=action["cap"]-128 and
                            len(action["final_ids"])<=FINAL_CAP,"Invalid action length")
                    require(action["full_generated_tokens"]==len(row["prefix_ids"])+len(action["reason_ids"])+len(action["final_ids"]),"Incomplete token accounting")
        roles[role]=rows;hiddens[role]=hidden
    require(model["training_ids"]==[r["id"] for r in roles["train"]],"Changed training roster")
    rows,hidden=roles["validation"],hiddens["validation"]
    audit_seals(rows,hidden,read_jsonl(source/"validation-seals.jsonl"),manifest,model)
    audited_utc=datetime.now(timezone.utc).isoformat()
    # This is the first answer-column read in this analysis. All audits precede it.
    answers=pq.read_table(official,columns=["answer"]).column("answer").to_pylist()
    gold={r["id"]:answers[int(r["id"].split(":")[-1])].rsplit("####",1)[1].strip() for r in rows}
    correct,tokens=arrays(rows,gold)
    # Use sealed choices; replay above is only an integrity check.
    sealed=read_jsonl(source/"validation-seals.jsonl")
    choices={name:sum((s["decisions"]["policies"][name]["choices"] for s in sealed),[]) for name in ("selected","constant","fixed384")}
    predictions={name:{key:np.asarray(sum((s["decisions"]["policies"][name][key] for s in sealed),[]))
                       for key in ("gain","tokens")} for name in ("selected","constant")}
    validation={}
    for name in choices:
        p=predictions["constant" if name=="fixed384" else name]
        validation[name]=metrics(correct,tokens,p["gain"],p["tokens"],np.asarray(choices[name]),config["fixed_price"])
        if name=="fixed384":
            validation[name].pop("gain_mse");validation[name].pop("cost_mae")
    bootstrap=np.random.default_rng(config["cv_seed"]).integers(0,len(rows),(config["bootstrap_questions"],len(rows)))
    comparisons={}
    for name in ("constant","fixed384"):
        a,b=validation["selected"],validation[name]
        q=np.asarray(a["question_accuracy"])-b["question_accuracy"]
        t=np.asarray(b["question_tokens"])-a["question_tokens"]
        utility=q+config["fixed_price"]*t/1024
        comparisons[name]={label:dict(mean=float(v.mean()),ci95=np.quantile(v[bootstrap].mean(1),[.025,.975]).tolist())
                           for label,v in (("accuracy_difference",q),("tokens_saved",t),("utility_difference",utility))}
    report=dict(status="audited",fixture_only=False,scope="Fresh development screen; no confirmatory outcome claims",counts=COUNTS,
                repeats=REPEATS,nonaliased_actions=nonaliased,final_cap_hits=cap_hits,chosen=model["chosen"],
                model_sha256=manifest["model_sha256"],validation_seal_audit_passed_utc=audited_utc,
                validation_answers_first_read_after_audit=True,validation=validation,comparisons=comparisons,
                cv={k:model[k] for k in ("cv_relative_gain_mse_improvement","cv_utility_delta","training_gate_passed")},
                development_gate=development_gate(model,validation,config),
                source_sha256={p.name:digest(p) for p in source.iterdir() if p.is_file()},
                finished_utc=datetime.now(timezone.utc).isoformat())
    destination.mkdir(parents=True,exist_ok=True);write_json(destination/"RESULTS.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--destination",required=True)
    a=p.parse_args();r=analyze(a.source,a.destination)
    print(json.dumps({k:r[k] for k in ("status","chosen","cv","comparisons","development_gate")},indent=2))
