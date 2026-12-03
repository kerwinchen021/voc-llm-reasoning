"""Freeze a fresh MATH-500 cohort without copying answer keys into the repository."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


DATASET = "HuggingFaceH4/MATH-500"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
ORDERED_IDS_SHA256 = "13a4f2196079c7f48352d35052192c210742e0196f8a6e8e1b56fc7a7277628d"
INITIAL_IDS_SHA256 = "4aa05ffb293f3bb49114743560b1cab682624708d7b4487ce64512f52fe369bb"
HARD_IDS_SHA256 = "93079f574baaef38c817ffb92c8c1ae7b9d6b4ee7e1ebf1964b3f3152d52fdd7"
SEED = 20261130
SIZE = 50
HERE = Path(__file__).resolve().parent


def digest(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def problem_id(row):
    return "math500:" + row["unique_id"]


def load_rows(dataset_jsonl=None):
    if dataset_jsonl:
        with Path(dataset_jsonl).open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install datasets or supply --dataset-jsonl") from exc
        rows = list(load_dataset(DATASET, split="test", revision=REVISION))
    ids = [problem_id(row) for row in rows]
    if len(ids) != 500 or len(set(ids)) != 500 or digest(ids) != ORDERED_IDS_SHA256:
        raise ValueError("MATH-500 row order or revision differs from the frozen cohort")
    return rows


def read_ids(path):
    ids = Path(path).read_text(encoding="utf-8").splitlines()
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Expected exactly 50 distinct historical question IDs: " + str(path))
    return ids


def select(rows):
    initial = read_ids(HERE / "archive/initial50/selected_ids.txt")
    hard = read_ids(HERE / "archive/hard50/selected_ids.txt")
    if digest(initial) != INITIAL_IDS_SHA256 or digest(hard) != HARD_IDS_SHA256:
        raise ValueError("Historical cohort IDs differ from their frozen manifests")
    if set(initial) & set(hard):
        raise ValueError("Historical cohorts overlap")
    all_ids = {problem_id(row) for row in rows}
    if not set(initial + hard) <= all_ids:
        raise ValueError("Historical IDs are absent from the frozen MATH-500 revision")
    remaining = [row for row in rows if problem_id(row) not in set(initial + hard)]
    if len(remaining) != 400:
        raise ValueError("Expected 400 unseen questions")
    random.Random(SEED).shuffle(remaining)
    selected = remaining[:SIZE]
    return [problem_id(row) for row in selected], Counter(row["level"] for row in selected)


def write_verified(path, content):
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Frozen selection already exists with different content: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", help="Optional local copy of the pinned test split in original order")
    parser.add_argument("--out-dir", type=Path, default=HERE / "holdout50")
    parser.add_argument("--questions-out", type=Path,
                        help="Optional question-only JSONL for a frozen online runner (no answers)")
    args = parser.parse_args()
    rows = load_rows(args.dataset_jsonl)
    selected, levels = select(rows)
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "ordered_ids_sha256": ORDERED_IDS_SHA256,
        "selector_seed": SEED,
        "historical_excluded": 100,
        "questions": SIZE,
        "selected_ids_sha256": digest(selected),
        "levels": {str(level): levels[level] for level in sorted(levels)},
    }
    write_verified(args.out_dir / "selected_ids.txt", "\n".join(selected) + "\n")
    write_verified(args.out_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    if args.questions_out:
        by_id = {problem_id(row): row for row in rows}
        questions = ({"problem_id": identifier, "problem": by_id[identifier]["problem"],
                      "subject": by_id[identifier]["subject"], "level": by_id[identifier]["level"]}
                     for identifier in selected)
        write_verified(args.questions_out, "".join(json.dumps(item, ensure_ascii=False) + "\n"
                                                   for item in questions))
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
