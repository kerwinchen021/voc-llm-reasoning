"""Describe repeat noise without treating repeated answers as new questions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import BANK
from scripts.repeated_pilot_model import arrays, numeric, predict
from voc_controller.pipeline import read_jsonl, write_json


def decompose(prediction, reference, contrasts):
    """Each axis is [question, repeat, action], predictions omit repeat axis."""
    require(contrasts.ndim==3 and contrasts.shape[1]>=2,"Need at least two repeats")
    require(prediction.shape==reference.shape==contrasts.mean(1).shape,"Mismatched arrays")
    observed=contrasts.mean(1)
    noise=contrasts.var(1,ddof=1)/contrasts.shape[1]
    loss=(prediction-observed)**2
    reference_loss=(reference-observed)**2
    difference=(loss-reference_loss).mean(1)
    return dict(observed_mse=float(loss.mean()),reference_observed_mse=float(reference_loss.mean()),
                estimated_sampling_noise=float(noise.mean()),
                noise_corrected_mse=float((loss-noise).mean()),
                reference_noise_corrected_mse=float((reference_loss-noise).mean()),
                paired_mse_difference=float(difference.mean()),question_loss_differences=difference.tolist(),
                note="Negative noise-corrected estimates are retained. Unbiasedness requires predictions fixed independently of these repeats; finite-sample corrected values need not be nonnegative.")


def analyze(source,destination):
    import pyarrow.parquet as pq
    source,destination=Path(source),Path(destination)
    require(not destination.exists(),"Preserve earlier exploratory diagnostics")
    manifest=json.loads((source/"manifest.json").read_text())
    config=json.loads((BANK/"manifest.json").read_text())
    require(manifest["status"]=="complete" and not manifest["fixture_only"],"Require real complete pilot")
    for name,key in (("train.jsonl","train_sha256"),("evaluation.jsonl","evaluation_sha256"),
                     ("evaluation-hidden.npy","evaluation_hidden_sha256"),("model.json","model_sha256")):
        require(digest(source/name)==manifest[key],"Changed pilot input")
    official=Path("outputs/pinned-gsm8k/train.parquet")
    require(digest(official)==config["official_train_sha256"],"Changed source")
    train_rows=read_jsonl(source/"train.jsonl");test=read_jsonl(source/"evaluation.jsonl")
    # This cohort has already been evaluated and is explicitly development-exposed.
    answers=pq.read_table(official,columns=["answer"]).column("answer").to_pylist()
    gold={r["id"]:answers[int(r["id"].split(":")[-1])].rsplit("####",1)[1].strip() for r in train_rows+test}
    train_correct,_=arrays(train_rows,gold);correct,_=arrays(test,gold)
    constant=train_correct.mean((0,1))[1:]-train_correct[:,:,0].mean()
    reference=np.tile(constant,(len(test),1))
    contrasts=correct[:,:,1:]-correct[:,:,:1]
    model=json.loads((source/"model.json").read_text());hidden=np.load(source/"evaluation-hidden.npy",allow_pickle=False)
    x=numeric(test);bootstrap=np.random.default_rng(20261115).integers(0,len(test),(4000,len(test)))
    reports={}
    for name,head in model["models"].items():
        prediction=predict(head,x,hidden)["gain"][:,1:]
        report=decompose(prediction,reference,contrasts)
        loss=np.asarray(report["question_loss_differences"])
        report["paired_difference_question_bootstrap_ci95"]=np.quantile(loss[bootstrap].mean(1),[.025,.975]).tolist()
        reports[name]=report
    result=dict(captured_utc=datetime.now(timezone.utc).isoformat(),scope="Post-hoc diagnostic on already exposed pilot evaluation; not a new confirmation or a change to another registered gate",questions=len(test),repeats=correct.shape[1],reference="Constant fitted to original training questions only",reports=reports,source_commit=manifest["source_commit"],source_sha256={n:digest(source/n) for n in ("train.jsonl","evaluation.jsonl","evaluation-hidden.npy","model.json")})
    destination.mkdir(parents=True);write_json(destination/"DIAGNOSTIC.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True);p.add_argument("--destination",required=True)
    a=p.parse_args();result=analyze(a.source,a.destination)
    print(json.dumps({name:{k:v for k,v in r.items() if k!='question_loss_differences'} for name,r in result["reports"].items()},indent=2))
