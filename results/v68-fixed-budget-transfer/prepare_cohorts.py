"""Generate the preregistered MATH-500 development and test cohorts."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
SOURCE = ROOT / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots" / REVISION / "test.jsonl"
SOURCE_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
SEED = 20261204
SIZE = {"dev": 24, "test": 100}
PRIOR = (
    "evaluation/zhuowei/archive/initial50/selected_ids.txt",
    "evaluation/zhuowei/archive/hard50/selected_ids.txt",
    "evaluation/zhuowei/holdout50/selected_ids.txt",
    ".cache/v68-eval-src-585a68e/inference/smoke3_ids.txt",
    "results/v68-math500-20261203/dev/ids.txt",
    "results/v68-stop-examples/ids.txt",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode_ids(ids):
    return ("\n".join(ids) + "\n").encode()


def frozen_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing frozen file differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def main():
    raw = SOURCE.read_bytes()
    if sha(raw) != SOURCE_SHA:
        raise ValueError("Unexpected official MATH-500 test file hash")
    questions = {}
    for line in raw.splitlines():
        row = json.loads(line)
        qid = "math500:" + row["unique_id"]
        if qid in questions:
            raise ValueError(f"Duplicate dataset ID: {qid}")
        questions[qid] = {"problem_id": qid, "problem": row["problem"], "subject": row["subject"], "level": row["level"]}
    if len(questions) != 500:
        raise ValueError("Expected 500 MATH-500 questions")

    exclusions = {p: (ROOT / p).read_text().splitlines() for p in PRIOR}
    # Also cover any one-question pilot or other MATH IDs recorded in earlier local run manifests.
    manifests = sorted((ROOT / "outputs").rglob("manifest.json"))
    old_runs = set()
    for path in manifests:
        old_runs.update(re.findall(rb"math500:test/[a-z_]+/[0-9]+\.json", path.read_bytes()))
    exclusions["outputs/**/manifest.json (unique MATH-500 IDs)"] = sorted(item.decode() for item in old_runs)
    exposed = set().union(*(set(ids) for ids in exclusions.values()))
    if not exposed <= set(questions):
        raise ValueError("Prior experiment contains IDs outside the pinned dataset")

    ordered = sorted(set(questions) - exposed)
    random.Random(SEED).shuffle(ordered)
    start = 0
    files = {}
    summary = {}
    for name, count in SIZE.items():
        ids = ordered[start:start + count]
        if len(ids) != count:
            raise ValueError("Insufficient eligible IDs")
        start += count
        id_bytes = encode_ids(ids)
        question_bytes = "".join(json.dumps(questions[qid], ensure_ascii=False) + "\n" for qid in ids).encode()
        files[HERE / name / "ids.txt"] = id_bytes
        files[HERE / name / "questions.jsonl"] = question_bytes
        levels = Counter(questions[qid]["level"] for qid in ids)
        summary[name] = {"size": count, "ids_sha256": sha(id_bytes),
                         "questions_jsonl_sha256": sha(question_bytes), "level_counts": dict(sorted(levels.items()))}
    manifest = {
        "dataset": "HuggingFaceH4/MATH-500", "revision": REVISION, "dataset_file_sha256": SOURCE_SHA,
        "seed": SEED, "selection": "Sort unexposed IDs lexically, use random.Random(seed).shuffle once, then take 24 dev and the next 100 test IDs without replacement.",
        "excluded_unique": len(exposed), "excluded_ids_sorted": sorted(exposed),
        "excluded_ids_sha256": sha(encode_ids(sorted(exposed))), "remaining_before_selection": len(ordered),
        "prior_sources": {src: {"unique": len(set(ids)), "ids_sha256_sorted": sha(encode_ids(sorted(set(ids))))}
                          for src, ids in exclusions.items()}, "cohorts": summary,
    }
    files[HERE / "cohorts.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    for path, data in files.items():
        frozen_write(path, data)
    print(json.dumps({"excluded": len(exposed), "eligible": len(ordered), "cohorts": summary}))


if __name__ == "__main__":
    main()
