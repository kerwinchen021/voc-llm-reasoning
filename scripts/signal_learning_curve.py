"""Exploratory training-only sample-size diagnostic; never read validation."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import KFold

from scripts.audit_compare_study import digest, require
from scripts.confidence_signal_model import design
from scripts.nonlinear_signal_model import fit_candidate, predict_candidate
from scripts.repeated_pilot_model import arrays, numeric, targets
from scripts.signal_scale_design import BANK
from scripts.signal_scale_model import choices, metrics
from voc_controller.pipeline import read_jsonl, write_json


def run(source, nonlinear_audit, confidence_directory, output):
    require(not output.exists(), "Preserve earlier learning curves")
    start=time.perf_counter()
    receipt=json.loads(nonlinear_audit.read_text())
    confidence=json.loads((confidence_directory/"DIAGNOSTIC.json").read_text())
    require(receipt["validation_used"] is False and receipt["audit_passed_utc"], "Missing training-only audit")
    for name,sha in receipt["training_source_sha256"].items():
        require(digest(source/name)==sha, "Changed audited training data")
    require(confidence["training_source_sha256"]==receipt["training_source_sha256"], "Different confidence training bank")
    require(digest(confidence_directory/"confidence.npy")==confidence["features_sha256"], "Changed confidence features")
    rows=read_jsonl(source/"train.jsonl");bank=read_jsonl(BANK/"train.jsonl")
    require([r["id"] for r in rows]==[r["id"] for r in bank], "Different training roster")
    hidden=np.load(source/"train-hidden.npy",allow_pickle=False)
    extra=np.load(confidence_directory/"confidence.npy",allow_pickle=False)
    x=numeric(rows); xc=design(rows,extra)
    correct,tokens=arrays(rows,{r["id"]:r["answer"] for r in bank});y=targets(correct,tokens)
    methods={"constant":dict(mode="constant",alpha=0.),
             "full_hidden":dict(mode="full_hidden",alpha=100.),
             "numeric_forest":dict(mode="numeric_forest",max_depth=4,min_samples_leaf=32),
             "confidence_forest":dict(mode="numeric_forest",max_depth=4,min_samples_leaf=32)}
    output.mkdir(parents=True)
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        sizes=[64,128,256,"all_outer_training"],methods=methods,fold_seed=20261115,folds=6,
        subset_order="Nested SHA256(learning-curve-v1|question-id) ranks within each outer training fold",
        interpretation="Exploratory diagnostic on development-exposed TRAINING only; not a fresh validation or causal proof that more data will help.",
        source_sha256=digest(__file__),training_audit_sha256=digest(nonlinear_audit),
        confidence_audit_sha256=digest(confidence_directory/"DIAGNOSTIC.json"),validation_used=False)
    write_json(output/"PROTOCOL.json",protocol)
    contrasts=correct[:,:,1:]-correct[:,:,:1]
    noise=float(contrasts.var(axis=1,ddof=1).mean()/correct.shape[1])
    folds=list(KFold(6,shuffle=True,random_state=20261115).split(rows));points=[]
    for requested in protocol["sizes"]:
        predictions={name:(np.zeros((len(rows),3)),np.zeros((len(rows),3))) for name in methods}
        fold_sizes=[];ids=[]
        for fold,(fit,hold) in enumerate(folds):
            order=sorted(fit,key=lambda i:hashlib.sha256(("learning-curve-v1|"+rows[i]["id"]).encode()).digest())
            subset=np.asarray(order if isinstance(requested,str) else order[:requested])
            fold_sizes.append(len(subset));ids.append(dict(fold=fold,fit_ids=[rows[i]["id"] for i in subset],hold_ids=[rows[i]["id"] for i in hold]))
            for name,candidate in methods.items():
                features=xc if name=="confidence_forest" else x
                head=fit_candidate(features[subset],hidden[subset],y[subset],candidate,20261115+fold+1)
                gain,cost=predict_candidate(head,features[hold],hidden[hold])
                predictions[name][0][hold]=gain;predictions[name][1][hold]=cost
        results={name:metrics(correct,tokens,g,c,choices(g,c,rows,.15),.15) for name,(g,c) in predictions.items()}
        constant=results["constant"]
        for item in results.values():
            item.update(relative_gain_mse_improvement=1-item["gain_mse"]/constant["gain_mse"],
                utility_difference=item["utility"]-constant["utility"],
                noise_corrected_mse=item["gain_mse"]-noise)
        point=dict(requested_training_size=requested,mean_fold_training_size=float(np.mean(fold_sizes)),
                   fold_training_sizes=fold_sizes,fold_ids=ids,results=results)
        points.append(point)
        print(json.dumps(dict(size=requested,results={k:{m:v[m] for m in ("gain_mse","relative_gain_mse_improvement","utility_difference")} for k,v in results.items()})),flush=True)
    report=dict(status="training_only_exploratory",validation_used=False,questions=len(rows),repeats=correct.shape[1],
        estimated_repeat_noise_mse=noise,points=points,total_s=time.perf_counter()-start,
        protocol_sha256=digest(output/"PROTOCOL.json"),finished_utc=datetime.now(timezone.utc).isoformat(),
        interpretation=protocol["interpretation"])
    write_json(output/"DIAGNOSTIC.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","nonlinear-audit","confidence-directory","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();run(a.source,a.nonlinear_audit,a.confidence_directory,a.output)
