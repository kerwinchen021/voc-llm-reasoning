"""Freeze fresh development questions and a gate before larger signal collection."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from scripts.audit_compare_study import digest, require
from scripts.repeated_pilot_design import CAPS, FINAL_CAP, question_key
from scripts.sequential_stopping import MODEL_ID, REVISION
from voc_controller.pipeline import read_jsonl, write_json

BANK = Path("examples/cohorts/signal-scale-20261114")
COUNTS = {"train": 512, "validation": 128}
REPEATS = {"train": 4, "validation": 2}


def prepare():
    import pyarrow.parquet as pq
    from scripts.token004_design import exclusions, COHORT
    require(not BANK.exists(), "Preserve the original development registration")
    source = Path("outputs/pinned-gsm8k/train.parquet")
    old_pin = json.loads(Path("examples/cohorts/paired-flip-stopping-20261113/manifest.json").read_text())
    require(digest(source) == old_pin["official_train_sha256"], "Changed pinned source")
    ids, texts = exclusions()
    for path in COHORT.glob("*.jsonl"):
        for row in read_jsonl(path):
            ids.add(row["id"]); texts.add(question_key(row["question"]))
    # Conservatively exclude IDs mentioned anywhere in the tracked data/config
    # history, even if the older exposure helper did not recognize that format.
    paths = subprocess.check_output(["git", "ls-files", "examples", "artifacts", "configs"], text=True).splitlines()
    exposure_sources = {}
    for name in paths:
        path = Path(name)
        if path.suffix not in (".json", ".jsonl"):
            continue
        content = path.read_text()
        found = set(re.findall(r"gsm8k:(?:train|test):\d+", content))
        if found:
            ids.update(found); exposure_sources[name] = digest(path)
    available, unique = [], set(texts)
    for index, row in enumerate(pq.read_table(source).to_pylist()):
        pid, key = f"gsm8k:train:{index}", question_key(row["question"])
        if pid in ids or key in unique:
            continue
        unique.add(key)
        rank = hashlib.sha256(("signal-scale-v1|"+pid+"|"+key).encode()).digest()
        available.append((rank, dict(id=pid, question=row["question"], answer=row["answer"].rsplit("####",1)[1].strip())))
    available = [row for _, row in sorted(available)]
    require(len(available) >= sum(COUNTS.values()), "Insufficient previously unassigned questions")
    BANK.mkdir(parents=True)
    hashes, offset = {}, 0
    for role, n in COUNTS.items():
        rows = available[offset:offset+n]; offset += n
        path = BANK / (role+".jsonl")
        # Validation answers stay in the local pinned source and are not shipped
        # in the cohort. They are opened once after model/decision seals audit.
        if role == "validation":
            rows = [{k:row[k] for k in ("id", "question")} for row in rows]
        path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))
        hashes[role] = digest(path)
    exposure = dict(captured_utc=datetime.now(timezone.utc).isoformat(), previously_exposed_ids=sorted(ids),
                    tracked_sources_sha256=exposure_sources, excluded_question_keys=len(texts),
                    eligible_unused_questions=len(available), method="Prior exposure helper plus every tracked JSON/JSONL ID in examples, artifacts and configs; duplicate normalized questions excluded")
    write_json(BANK/"exposure.json", exposure)
    manifest = dict(schema=1, purpose="Fresh signal development; not confirmatory evaluation", counts=COUNTS,
        repeats=REPEATS, caps=list(CAPS), checkpoint_tokens=128, final_answer_cap=FINAL_CAP, batch_size=32,
        model=MODEL_ID, revision=REVISION, sampling=dict(temperature=.6,top_p=.95,top_k=20),
        seed=20261114, seed_namespace="repeated-pilot-v1, using entirely disjoint question IDs",
        engine="vLLM FP16 eager, no prefix cache, 16 active sequences; acquisition batch 32",
        cohort_sha256=hashes, official_train_sha256=digest(source), exposure_sha256=digest(BANK/"exposure.json"),
        fixed_price=.15, outer_folds=6, inner_folds=4, cv_seed=20261115,
        candidates=[dict(mode="constant",alpha=0.)]+[dict(mode=mode,alpha=alpha)
            for mode, alphas in (("numeric",[1.,10.,100.]),
                                  ("full_hidden",[.01,.1,1.,10.,100.]),("full_hidden_numeric",[.01,.1,1.,10.,100.]))
            for alpha in alphas],
        selection="Minimum question-level net-gain MSE on training-only CV; ties favor constant; no validation tuning",
        gate=dict(minimum_cv_gain_mse_improvement=.05,minimum_validation_gain_mse_improvement=.05,
                  minimum_validation_token_saving=.05,maximum_validation_accuracy_drop=.01,
                  positive_cv_and_validation_utility=True,
                  references="fold-trained constant for CV; train-fitted constant and Fixed384 for validation",
                  interpretation="Development screen only. All conditions must pass. Not a statistical noninferiority claim."),
        bootstrap_questions=4000, validation_answers_shipped=False,
        maximum_branch_requests=sum(COUNTS[r]*REPEATS[r]*len(CAPS) for r in COUNTS),
        registered_utc=datetime.now(timezone.utc).isoformat())
    write_json(BANK/"manifest.json", manifest)
    return manifest


def validate_bank():
    spec = json.loads((BANK/"manifest.json").read_text())
    require(spec["counts"] == COUNTS and spec["repeats"] == REPEATS, "Changed acquisition size")
    require(digest(BANK/"exposure.json") == spec["exposure_sha256"], "Changed exposure ledger")
    exposed = set(json.loads((BANK/"exposure.json").read_text())["previously_exposed_ids"])
    seen, texts = set(), set()
    for role, n in COUNTS.items():
        path = BANK/(role+".jsonl")
        require(digest(path) == spec["cohort_sha256"][role], "Changed development roster")
        rows = read_jsonl(path); require(len(rows)==n, "Changed sample count")
        for row in rows:
            pid, key = row["id"], question_key(row["question"])
            require(pid not in seen|exposed and key not in texts, "Question exposure or duplication")
            require(set(row)==({"id","question","answer"} if role=="train" else {"id","question"}), "Unexpected label fields")
            seen.add(pid); texts.add(key)
    return spec


if __name__ == "__main__":
    result = prepare()
    print(json.dumps({k:result[k] for k in ("counts","repeats","maximum_branch_requests","cohort_sha256")},indent=2))
