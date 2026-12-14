"""Audit sealed outcomes, grade locally, and produce question-clustered estimates."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.diagnose_paired_training import paired_noise, aggregate
from scripts.repeated_pilot_design import BANK, CAPS, COUNTS, REPEATS, FINAL_CAP, sample_seed, validate_bank
from scripts.repeated_pilot_model import arrays, decisions, numeric, predict, policy_values
from scripts.run_repeated_pilot import prefix_hash, hidden_hash
from voc_controller.pipeline import read_jsonl, write_json


def confidence(a,b,bootstrap):
    delta=a-b
    samples=delta[bootstrap].mean(axis=1)
    return dict(mean=delta.mean(axis=0).tolist(),ci95=np.quantile(samples,[.025,.975],axis=0).T.tolist())


def audit_seals(rows, hidden, seals, manifest, choices):
    require([s["offset"] for s in seals]==list(range(0,len(rows),8)),"Missing or duplicated decision seals")
    for seal in seals:
        k=seal["offset"];batch=rows[k:k+8]
        require(seal["role"]=="evaluation" and seal["ids"]==[r["id"] for r in batch],"Wrong sealed roster")
        require(manifest["validation_lock_epoch"]<=seal["sealed_epoch"]<=min(r["outcomes_started_epoch"] for r in batch),
                "Evaluation decisions were not sealed before outcomes")
        require(seal["model_sha256"]==manifest["model_sha256"] and
                seal["validation_lock_sha256"]==manifest["validation_lock_sha256"],"Unlocked evaluation")
        require(seal["prefix_sha256"]==[r["prefix_sha256"] for r in batch],"Wrong sealed prefixes")
        require(seal["hidden_sha256"]==hidden_hash(hidden[k:k+8]),"Changed sealed representations")
        require(set(seal["decisions"]["choices"])==set(choices),"Changed policy menu")
        for name,choice in choices.items():
            require(seal["decisions"]["choices"][name]==choice[k:k+8],"Retrospectively changed decision")


def analyze(source,destination):
    import pyarrow.parquet as pq
    from sklearn.metrics import roc_auc_score
    source,destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    cfg=validate_bank();manifest=json.loads((source/"manifest.json").read_text())
    require(manifest["status"]=="complete" and manifest["fixture_only"] is False,"Refuse incomplete or fixture evidence")
    require(manifest["registered_sha256"]==digest(BANK/"manifest.json"),"Changed protocol")
    require(digest(source/"model.json")==manifest["model_sha256"],"Changed trained model")
    require(digest(source/"validation-lock.json")==manifest["validation_lock_sha256"],"Changed validation choices")
    model=json.loads((source/"model.json").read_text());lock=json.loads((source/"validation-lock.json").read_text())
    # Read only question text until every trace and decision seal has passed.
    official=Path("outputs/pinned-gsm8k/train.parquet")
    require(digest(official)==cfg["official_train_sha256"],"Changed grading source")
    data=pq.read_table(official,columns=["question"]).to_pylist()
    roles={};hiddens={};truncated={};seen=set()
    for role,n in COUNTS.items():
        path=source/(role+".jsonl")
        require(digest(path)==manifest[role+"_sha256"],"Changed outcome file")
        require(digest(source/(role+"-hidden.npy"))==manifest[role+"_hidden_sha256"],"Changed representations")
        require(digest(source/(role+"-seals.jsonl"))==manifest[role+"_seals_sha256"],"Changed acquisition seals")
        rows=read_jsonl(path);bank=read_jsonl(BANK/(role+".jsonl"))
        require(len(rows)==n and [r["id"] for r in rows]==[r["id"] for r in bank],"Wrong or incomplete roster")
        hidden=np.load(source/(role+"-hidden.npy"));require(hidden.shape[0]==n and np.isfinite(hidden).all(),"Bad hidden representations")
        truncated[role]=0
        for r,b in zip(rows,bank,strict=True):
            require(r["id"] not in seen and r["question"]==b["question"],"Duplicated or changed question")
            seen.add(r["id"])
            d=data[int(r["id"].split(":")[-1])]
            require(d["question"]==r["question"],"Wrong official question")
            require(prefix_hash(r)==r["prefix_sha256"] and 0<len(r["prefix_ids"])<=128,"Changed prefix")
            require(r["prefix_seed"]==sample_seed(r["id"],-1,128,"prefix"),"Changed prefix RNG")
            require(len(r["rollouts"])==REPEATS[role],"Wrong repeat count")
            for j,repeat in enumerate(r["rollouts"]):
                require([a["cap"] for a in repeat]==list(CAPS),"Missing branch")
                for a in repeat:
                    if a.get("aliased_stop"):
                        require(r["prefix_finish"]!="length","Invalid STOP alias")
                    else:
                        require(a["final_seed"]==sample_seed(r["id"],j,a["cap"],"final") and
                                a["reason_seed"]==sample_seed(r["id"],j,a["cap"],"reason"),"Changed action RNG")
                    require(a["repeat"]==j and len(a["reason_ids"])<=a["cap"]-128 and len(a["final_ids"])<=FINAL_CAP,"Invalid output length")
                    require(a["full_generated_tokens"]==len(r["prefix_ids"])+len(a["reason_ids"])+len(a["final_ids"]),"Incomplete token accounting")
                    truncated[role]+=a["final_finish"]=="length"
        roles[role]=rows;hiddens[role]=hidden
    require(model["training_ids"]==[r["id"] for r in roles["train"]],"Training roster mismatch")
    test=roles["evaluation"];hidden=hiddens["evaluation"]
    decision=decisions(model,test,hidden)
    seals=read_jsonl(source/"evaluation-seals.jsonl")
    audit_seals(test,hidden,seals,manifest,decision["choices"])
    answers=pq.read_table(official,columns=["answer"]).column("answer").to_pylist()
    gold={r["id"]:answers[int(r["id"].split(":")[-1])].rsplit("####",1)[1].strip()
          for rows in roles.values() for r in rows}
    correct,tokens=arrays(test,gold)
    values=policy_values(correct,tokens,decision["choices"])
    boot=np.random.default_rng(20261114).integers(0,len(test),(2000,len(test)))
    primary=values[lock["primary"]["voc"]];baseline=values[lock["primary"]["baseline"]]
    metrics=[]
    for name,v in values.items():
        ci=np.quantile(v[boot].mean(1),[.025,.975],axis=0).T
        metrics.append(dict(policy=name,accuracy=float(v[:,0].mean()),full_tokens=float(v[:,1].mean()),
                            accuracy_low=float(ci[0,0]),accuracy_high=float(ci[0,1]),
                            tokens_low=float(ci[1,0]),tokens_high=float(ci[1,1]),
                            stop_fraction=float(np.mean(np.asarray(decision["choices"][name])==0))))
    with (destination/"policy-metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]),lineterminator="\n");writer.writeheader();writer.writerows(metrics)
    frozen=[]
    for target in (300,400,500,600,700,800):
        value={}
        for family in ("voc","baseline"):
            recipe=lock["frozen_token_recipes"][family][str(target)]
            if recipe is not None:
                value[family]=sum(values[name]*weight for name,weight in recipe)
        frozen.append(dict(target=target,means={k:v.mean(0).tolist() for k,v in value.items()},
                           paired_difference=confidence(value["voc"],value["baseline"],boot) if len(value)==2 else None))
    tc,tt=arrays(roles["train"],gold)
    noise=[]
    for k,cap in enumerate(CAPS[1:],1):
        eligible=[i for i,r in enumerate(roles["train"]) if r["prefix_finish"]=="length"]
        noise.append(dict(cap=cap,**aggregate([paired_noise(tc[i,:,0],tc[i,:,k]) for i in eligible])) if eligible
                     else dict(cap=cap,questions=0,note="No nonterminal training prefixes"))
    diagnostic={}
    x=numeric(test)
    for name,head in model["models"].items():
        pred=predict(head,x,hidden)
        empirical=correct.mean(1)[:,1:]-correct.mean(1)[:,0,None]
        auc={}
        for k,cap in enumerate(CAPS[1:]):
            for label,truth in (("rescue",(correct[:,:,0]==0)&(correct[:,:,k+1]==1)),
                                ("spoil",(correct[:,:,0]==1)&(correct[:,:,k+1]==0))):
                yy=truth.ravel();scores=np.repeat(pred[label][:,k],correct.shape[1])
                auc[f"{label}/{cap}"]=float(roc_auc_score(yy,scores)) if len(set(yy))==2 else None
        diagnostic[name]=dict(net_gain_mse=float(np.mean((pred["gain"][:,1:]-empirical)**2)),
                              full_token_mae=float(np.mean(np.abs(pred["tokens"]-tokens.mean(1)))),auc=auc)
    report=dict(status="audited",questions=COUNTS,repeats=REPEATS,primary_model=model["primary_model"],
                validation_selected=lock["primary"],primary_vs_baseline=confidence(primary,baseline,boot),
                primary_vs_fixed384=confidence(primary,values["fixed/384"],boot),
                frozen_token_recipes=frozen,training_noise=noise,heldout_prediction=diagnostic,
                final_answer_truncations=truncated,fixture_only=False,
                checks=["frozen protocol","rosters disjoint","official questions match","model and lock hashes",
                        "exact prefix hashes","action seed streams","full token counts","sealed feature hashes",
                        "complete seal roster","decision seals precede outcomes and replay"],
                source_sha256={p.name:digest(p) for p in sorted(source.iterdir()) if p.is_file()},
                interpretation="Question-clustered 95% intervals conditional on observed prefixes and two evaluation repeats; pilot, not independent proof of population improvement",
                timing_scope=manifest["timing_scope"])
    write_json(destination/"AUDIT.json",report)
    write_json(destination/"validation-lock.json",lock)
    write_json(destination/"training-cv.json",model["candidate_cv"])
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--destination",required=True)
    a=p.parse_args();print(json.dumps(analyze(a.source,a.destination),indent=2))
