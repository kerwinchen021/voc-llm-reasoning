"""Audit fixed MATH mirrors and reserve candidates without model outcomes.

This is source preparation, not a sampled cohort or a performance evaluation.
The repository linked by the original authors combines the original partitions;
split provenance is therefore explicitly attributed to the split mirror.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from voc_baseline.grading import extract_answer


def question_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def group_rows(rows):
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[question_hash(row["problem"])].append(index)
    return dict(grouped)


def audit(source: Path, destination: Path, gold_surfaces: Path | None = None):
    import pyarrow.parquet as pq

    if destination.exists():
        raise ValueError("Preserve the existing source audit")
    receipt = json.loads((source / "SOURCE.json").read_text())
    for record in receipt["files"]:
        data = (source / record["local"]).read_bytes()
        assert len(data) == record["bytes"]
        assert hashlib.sha256(data).hexdigest() == record["sha256"]
    rows = {name: pq.read_table(source / (name + ".parquet")).to_pylist()
            for name in ("train", "test", "author-linked")}
    rows["math500"] = [json.loads(line) for line in (source / "math500.jsonl").read_text().splitlines()]
    groups = {name: group_rows(data) for name, data in rows.items()}
    keys = {name: set(group) for name, group in groups.items()}
    shared = keys["train"] & keys["test"]
    union = keys["train"] | keys["test"]
    assert union == keys["author-linked"], "Mirror problem inventories disagree"
    assert keys["math500"] <= keys["test"], "MATH-500 is not contained in this test mirror"
    # Compare complete source rows as multisets, not just problem membership.
    canonical = lambda r: json.dumps({k: r[k] for k in ("problem", "level", "solution", "type")}, sort_keys=True)
    row_counts = {name: Counter(canonical(row) for row in rows[name]) for name in rows if name != "math500"}
    combined = row_counts["train"] + row_counts["test"]
    discrepancies = sum((combined - row_counts["author-linked"]).values()) + sum((row_counts["author-linked"] - combined).values())
    duplicates = {name: [dict(question_sha256=key, indices=indices) for key, indices in group.items() if len(indices) > 1]
                  for name, group in groups.items()}
    extracted = {name: [extract_answer(r["solution"]) for r in data] for name, data in rows.items()}
    if gold_surfaces is not None:
        surfaces = [dict(id=f"math:{name}:{i}", answer=answer)
                    for name in ("train", "test") for i, answer in enumerate(extracted[name])]
        gold_surfaces.parent.mkdir(parents=True, exist_ok=True)
        with gold_surfaces.open("x") as handle:
            handle.write(json.dumps(surfaces) + "\n")
    missing = {name: [i for i, answer in enumerate(answers) if answer is None] for name, answers in extracted.items()}
    # String mismatches are not mathematical disagreements; a later symbolic
    # grading audit must inspect them without using any generated task outcomes.
    mismatch500 = []
    for i, row in enumerate(rows["math500"]):
        index = groups["test"][question_hash(row["problem"])][0]
        if extracted["test"][index] != row["answer"]:
            mismatch500.append(dict(math500_index=i, test_index=index, unique_id=row["unique_id"]))
    candidates = {
        "train": sorted(keys["train"] - shared - keys["math500"]),
        "test_without_math500": sorted(keys["test"] - shared - keys["math500"]),
    }
    report = dict(
        schema=1, captured_utc=datetime.now(timezone.utc).isoformat(),
        status="source_audit_only", performance_measured=False, sampled_cohort_frozen=False,
        provenance=dict(author_repository="https://github.com/hendrycks/math",
                        author_linked_mirror="https://huggingface.co/datasets/qwedsacf/competition_math",
                        split_mirror="https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval",
                        split_caveat="Split membership comes from the split mirror. Equality to the author-linked union does not independently certify original split membership."),
        files=receipt["files"], normalization="Collapse whitespace only; no semantic deduplication",
        row_counts={name: len(data) for name, data in rows.items()},
        unique_questions={name: len(group) for name, group in groups.items()},
        mirror_question_union_equal=True, full_record_multiset_discrepancies=discrepancies,
        duplicate_groups=duplicates,
        cross_partition_duplicates=[dict(question_sha256=key, train_indices=groups["train"][key], test_indices=groups["test"][key]) for key in sorted(shared)],
        math500_entirely_in_test=True, math500_train_overlap=len(keys["math500"] & keys["train"]),
        missing_boxed_answers=missing, math500_answer_string_mismatches=mismatch500,
        prospective_candidate_counts={name: len(values) for name, values in candidates.items()},
        candidate_inventory_sha256={name: hashlib.sha256(("\n".join(values) + "\n").encode()).hexdigest() for name, values in candidates.items()},
        required_before_execution=[
            "Remove cross-partition duplicates and deduplicate within each role",
            "Exclude all prior project exposures by normalized problem content, including MATH-500",
            "Pin the grader and audit unresolved gold answers before freezing the cohort",
            "Freeze role sizes, seed streams, models, stopping baselines, and analysis",
            "Keep validation and evaluation labels out of the acquisition source package",
            "Pass the currently registered signal-development gate before expanding GPU work",
        ],
        interpretation="Candidate counts are source capacity, not numbers of acquired or scored questions. No model accuracy or generalization result is implied.",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--gold-surfaces", type=Path)
    args = parser.parse_args()
    report = audit(args.source, args.destination, args.gold_surfaces)
    print(json.dumps({key: report[key] for key in (
        "status", "row_counts", "unique_questions", "full_record_multiset_discrepancies",
        "cross_partition_duplicates", "prospective_candidate_counts")}, indent=2))
