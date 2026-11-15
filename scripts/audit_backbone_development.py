"""Check every training trace, seed and batch seal before local grading."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import sample_seed
from scripts.run_repeated_pilot import prefix_hash, hidden_hash
from scripts.run_backbone_development import contract
from scripts.repeated_pilot_model import arrays
from voc_controller.pipeline import read_jsonl, write_json


def audit_rows(rows,repeats):
    require(len({r["id"] for r in rows})==len(rows),"Duplicated question")
    for r in rows:
        require(prefix_hash(r)==r["prefix_sha256"],"Changed prefix")
        require(r["prefix_seed"]==sample_seed(r["id"],-1,128,"prefix"),"Changed prefix seed")
        require(0<len(r["prefix_ids"])<=128 and len(r["rollouts"])==repeats,"Incomplete repetitions")
        for j,rep in enumerate(r["rollouts"]):
            require([a["cap"] for a in rep]==[128,256,384],"Missing action")
            for a in rep:
                require(a["repeat"]==j,"Changed repeat")
                if a.get("aliased_stop"):
                    require(r["prefix_finish"]!="length" and a["cap"]>128,"Invalid alias")
                    require(all(a[k]==rep[0][k] for k in ("reason_ids","final_ids","final_text","final_seed","reason_seed")),"Changed aliased outcome")
                else:
                    require(a["final_seed"]==sample_seed(r["id"],j,a["cap"],"final") and a["reason_seed"]==sample_seed(r["id"],j,a["cap"],"reason"),"Changed action seed")
                require(len(a["reason_ids"])<=a["cap"]-128 and len(a["final_ids"])<=4096,"Invalid length")
                require(a["full_generated_tokens"]==len(r["prefix_ids"])+len(a["reason_ids"])+len(a["final_ids"]),"Incomplete full-token accounting")


def audit(protocol_path,source,bank_path,out):
    p,roster,profile=contract(protocol_path);m=json.loads((source/"manifest.json").read_text())
    require(m["status"]=="complete_training_acquisition" and m["fixture_only"] is False,"Incomplete acquisition")
    require(m["protocol_sha256"]==digest(protocol_path),"Changed protocol")
    for filename,key in [("train.jsonl","train_sha256"),("prefixes.jsonl","prefixes_sha256"),("hidden.npy","hidden_sha256")]:
        require(digest(source/filename)==m[key],"Changed acquisition file")
    rows=read_jsonl(source/"train.jsonl");hidden=np.load(source/"hidden.npy",allow_pickle=False)
    require([r["id"] for r in rows]==[r["id"] for r in roster]==m["training_ids"],"Changed roster order")
    require(hidden.shape==(len(rows),profile["hidden_size"]) and np.isfinite(hidden).all() and hidden_hash(hidden)==m["hidden_array_sha256"],"Changed hidden states")
    audit_rows(rows,p["repeats"])
    for offset in range(0,len(rows),8):
        root=source/"batches";receipt=json.loads((root/f"{offset:04d}.receipt.json").read_text());seal_path=root/f"{offset:04d}.seal.json"
        seal=json.loads(seal_path.read_text());batch=rows[offset:offset+8]
        require(digest(root/f"{offset:04d}.jsonl")==receipt["sha256"] and digest(seal_path)==receipt["seal_sha256"],"Changed batch receipt")
        require(read_jsonl(root/f"{offset:04d}.jsonl")==batch,"Batch differs from combined archive")
        require(seal["ids"]==[r["id"] for r in batch] and seal["prefix_sha256"]==[r["prefix_sha256"] for r in batch],"Wrong batch seal")
        require(seal["protocol_sha256"]==digest(protocol_path) and seal["hidden_sha256"]==m["hidden_sha256"],"Unsealed protocol/features")
        require(seal["sealed_epoch"]<=min(r["outcomes_started_epoch"] for r in batch),"Outcomes preceded seal")
    # Answers remain local and are opened only after trace and seal checks.
    require(digest(bank_path)==p["local_answer_bank_sha256"],"Changed answer bank")
    answers={r["id"]:r for r in read_jsonl(bank_path)}
    require(all(answers[r["id"]]["question"]==r["question"] for r in rows),"Wrong answer question")
    correct,tokens=arrays(rows,{r["id"]:answers[r["id"]]["answer"] for r in rows})
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"training-arrays.npz",correct=correct,tokens=tokens,hidden=hidden)
    report=dict(status="audited_training_only",audit_passed_utc=datetime.now(timezone.utc).isoformat(),
        training_ids=[r["id"] for r in rows],validation_used=False,fixture_only=False,
        protocol_sha256=digest(protocol_path),manifest_sha256=digest(source/"manifest.json"),
        training_arrays_sha256=digest(out/"training-arrays.npz"),questions=len(rows),repeats=p["repeats"],
        action_records=int(correct.size),full_generated_tokens=int(tokens.sum()),
        final_cap_hits=sum(a["final_finish"]=="length" for r in rows for rep in r["rollouts"] for a in rep if not a.get("aliased_stop")))
    write_json(out/"AUDIT.json",report);return report


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("protocol","source","answer-bank","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.protocol,a.source,a.answer_bank,a.output),indent=2))
