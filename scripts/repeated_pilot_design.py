"""Freeze a small repeated-action study before collecting any new outcomes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.audit_compare_study import digest, require
from scripts.sequential_stopping import MODEL_ID, REVISION
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import read_jsonl, write_json

BANK = Path("examples/cohorts/repeated-pilot-20261114")
CAPS = (128, 256, 384)
COUNTS = {"train": 96, "validation": 48, "evaluation": 96}
REPEATS = {"train": 4, "validation": 2, "evaluation": 2}
SEED = 20261114
FINAL_CAP = 4096


def sample_seed(pid, repeat, cap, stage):
    # Different actions and repeats have independent streams. Pairing is by
    # question, exact initial prefix, and repeat, not an assumed RNG covariance.
    return derived_seed(SEED, pid, f"repeated-pilot-v1:{repeat}:{cap}:{stage}")


def question_key(text):
    return " ".join(text.split())


def prepare():
    import pyarrow.parquet as pq
    from scripts.token004_design import exclusions, COHORT
    require(not BANK.exists(), "Preserve the frozen cohort")
    source = Path("outputs/pinned-gsm8k/train.parquet")
    pin = json.loads(Path("examples/cohorts/paired-flip-stopping-20261113/manifest.json").read_text())
    require(digest(source) == pin["official_train_sha256"], "Changed official source")
    ids, texts = exclusions()
    # The older helper deliberately skips its own cohort; include that cohort too.
    for p in COHORT.glob("*.jsonl"):
        for r in read_jsonl(p):
            ids.add(r["id"]); texts.add(question_key(r["question"]))
    pool = []
    for index, row in enumerate(pq.read_table(source).to_pylist()):
        pid = f"gsm8k:train:{index}"
        key = question_key(row["question"])
        if pid in ids or key in texts:
            continue
        texts.add(key)
        rank = hashlib.sha256(("repeated-pilot-v1|"+pid+"|"+key).encode()).digest()
        pool.append((rank, dict(id=pid, question=row["question"],
                               answer=row["answer"].rsplit("####", 1)[1].strip())))
    pool = [r for _, r in sorted(pool)]
    require(len(pool) >= sum(COUNTS.values()), "Insufficient unused questions")
    BANK.mkdir(parents=True)
    offset = 0
    hashes = {}
    for role, n in COUNTS.items():
        rows = pool[offset:offset+n]; offset += n
        # Never ship evaluation answers to the inference runner.
        if role == "evaluation":
            rows = [dict(id=r["id"], question=r["question"]) for r in rows]
        path = BANK/(role+".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
        hashes[role] = digest(path)
    config = dict(schema=1, counts=COUNTS, repeats=REPEATS, caps=CAPS,
                  checkpoint_tokens=128, final_answer_cap=FINAL_CAP, batch_size=8,
                  model=MODEL_ID, revision=REVISION, seed=SEED,
                  engine="vllm, eager, FP16, no prefix caching; actual versions recorded",
                  sampling=dict(temperature=.6, top_p=.95, top_k=20),
                  cohort_sha256=hashes, official_train_sha256=digest(source),
                  previously_exposed_ids=len(ids), eligible_unused_questions=len(pool),
                  pairing="one exact prefix per question; independent action/stage/repeat RNG streams",
                  features="causal numeric prefix features plus frozen last-token hidden state; training-only PCA",
                  folds=6, ridge_alphas=[1., 10., 100.], pca_dimensions=16,
                  primary_selection="training-only grouped CV net-gain MSE; validation min full tokens at Fixed384 accuracy",
                  token_targets=[300, 400, 500, 600, 700, 800],
                  accuracy_targets=[.60, .65, .70, .75, .80],
                  bootstrap_questions=2000,
                  interpretation="pilot on 96 training questions; not a large-scale confirmation or latency speedup claim",
                  maximum_branch_requests=sum(COUNTS[r]*REPEATS[r]*len(CAPS) for r in COUNTS))
    write_json(BANK/"manifest.json", config)
    return config


def validate_bank():
    config = json.loads((BANK/"manifest.json").read_text())
    seen_ids, seen_texts = set(), set()
    for role, n in COUNTS.items():
        path = BANK/(role+".jsonl")
        require(digest(path) == config["cohort_sha256"][role], "Changed frozen cohort")
        rows = read_jsonl(path)
        require(len(rows) == n, "Changed cohort size")
        for r in rows:
            key = question_key(r["question"])
            require(r["id"] not in seen_ids and key not in seen_texts, "Question leakage")
            seen_ids.add(r["id"]); seen_texts.add(key)
            if role == "evaluation":
                require(set(r) == {"id", "question"}, "Evaluation labels must be absent")
    return config


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
