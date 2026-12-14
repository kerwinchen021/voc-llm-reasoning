"""Freeze a source-audited second-data-family reserve before model outcomes.

Public rosters contain IDs and question hashes only. Materialized questions and
training answers stay in a separate local bank; held-out answers are omitted.
This preparation does not authorize a GPU expansion or constitute evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from scripts.audit_math_source import group_rows, question_hash
from voc_baseline.grading import extract_answer

COUNTS = {"train": 512, "validation": 128, "evaluation": 1152}
NAMESPACE = "math-reserve-v1-20261114"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def historical_exposure():
    """Conservatively read every reachable JSON version in the data paths."""
    objects = {}
    raw = subprocess.check_output(
        ["git", "rev-list", "--objects", "--all", "--", "examples", "artifacts", "configs"], text=True)
    for line in raw.splitlines():
        sha, separator, name = line.partition(" ")
        if separator and name.endswith((".json", ".jsonl")):
            objects[sha] = name
    ids, hashes, scanned_bytes = set(), set(), 0
    strings = re.compile(r'"(?:question|problem)"\s*:\s*("(?:[^"\\]|\\.)*")')
    process = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        for sha in sorted(objects):
            process.stdin.write((sha + "\n").encode()); process.stdin.flush()
            header = process.stdout.readline().decode().split()
            if len(header) != 3 or header[0] != sha or header[1] != "blob":
                raise ValueError("Unexpected Git object: " + repr(header))
            size = int(header[2]); data = process.stdout.read(size)
            if len(data) != size or process.stdout.read(1) != b"\n":
                raise ValueError("Truncated Git object")
            scanned_bytes += size
            content = data.decode("utf-8")
            ids.update(re.findall(r"math:(?:train|test):\d+", content))
            for match in strings.finditer(content):
                hashes.add(question_hash(json.loads(match[1])))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Historical object reader failed")
    finally:
        if process.poll() is None:
            process.kill(); process.wait()
    return dict(captured_utc=datetime.now(timezone.utc).isoformat(),
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                reachable_json_blobs=objects, scanned_bytes=scanned_bytes,
                explicit_math_ids=sorted(ids), question_hashes=sorted(hashes),
                scope="All reachable Git JSON/JSONL versions in examples, artifacts and configs; question/problem string fields and MATH IDs. All MATH-500 is additionally excluded. Untracked local files and backbone pretraining are not certified by this scan.")


def eligible(rows, blocked_hashes, blocked_ids, split):
    unique = group_rows(rows)
    result = []
    for key, indices in unique.items():
        # Discard a normalized group if ANY alias is already exposed/ineligible.
        if key in blocked_hashes or any(f"math:{split}:{i}" in blocked_ids for i in indices):
            continue
        index = min(indices)
        pid = f"math:{split}:{index}"
        rank = hashlib.sha256((NAMESPACE + "|" + pid + "|" + key).encode()).hexdigest()
        result.append((rank, dict(id=pid, question_sha256=key)))
    return [row for _, row in sorted(result, key=lambda x: (x[0], x[1]["id"]))]


def materialize(rows, role, sources):
    bank = []
    for record in rows:
        _, split, index = record["id"].split(":")
        original = sources[split][int(index)]
        if question_hash(original["problem"]) != record["question_sha256"]:
            raise ValueError("Changed source question")
        row = dict(id=record["id"], question=original["problem"])
        if role == "train":
            row["answer"] = extract_answer(original["solution"])
            if row["answer"] is None:
                raise ValueError("Missing training gold")
        bank.append(row)
    return bank


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(source, output, bank):
    import pyarrow.parquet as pq

    if output.exists() or bank.exists():
        raise ValueError("Preserve the previous reserve and bank")
    audit_path = Path("artifacts/math-source-audit-20261114/AUDIT.json")
    grader_path = Path("artifacts/math-source-audit-20261114/GRADER_AUDIT.json")
    audit = json.loads(audit_path.read_text()); grader = json.loads(grader_path.read_text())
    if audit["full_record_multiset_discrepancies"] != 0:
        raise ValueError("Source mirror mismatch")
    for item in audit["files"]:
        if digest(source / item["local"]) != item["sha256"]:
            raise ValueError("Changed source: " + item["local"])
    if grader["grader_source_sha256"] != digest("voc_baseline/grading.py"):
        raise ValueError("Grader changed after the eligibility audit")
    sources = {split: pq.read_table(source / (split + ".parquet")).to_pylist() for split in ("train", "test")}
    math500 = [json.loads(line) for line in (source / "math500.jsonl").read_text().splitlines()]
    historical = historical_exposure()
    blocked_hashes = set(historical["question_hashes"])
    blocked_hashes.update(question_hash(row["problem"]) for row in math500)
    blocked_hashes.update(set(group_rows(sources["train"])) & set(group_rows(sources["test"])))
    grader_excluded = set(grader["missing_boxed_gold"] + grader["symbolically_unparsed_gold"])
    blocked_ids = set(historical["explicit_math_ids"]) | grader_excluded
    candidates = {split: eligible(rows, blocked_hashes, blocked_ids, split) for split, rows in sources.items()}
    if len(candidates["train"]) < COUNTS["train"] + COUNTS["validation"] or len(candidates["test"]) < COUNTS["evaluation"]:
        raise ValueError("Insufficient unassigned eligible questions")
    rosters = dict(train=candidates["train"][:COUNTS["train"]],
                   validation=candidates["train"][COUNTS["train"]:COUNTS["train"] + COUNTS["validation"]],
                   evaluation=candidates["test"][:COUNTS["evaluation"]])
    all_hashes = [r["question_sha256"] for rows in rosters.values() for r in rows]
    if len(set(all_hashes)) != sum(COUNTS.values()):
        raise ValueError("Cross-role duplicated question")
    output.mkdir(parents=True); bank.mkdir(parents=True)
    write_json(output / "EXPOSURE.json", historical)
    files = {}
    for role, rows in rosters.items():
        roster = output / (role + "-roster.json"); write_json(roster, rows)
        private = bank / (role + ".jsonl")
        private.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialize(rows, role, sources)))
        files[role] = dict(roster_sha256=digest(roster), materialized_sha256=digest(private), count=len(rows))
    manifest = dict(schema=1, frozen_utc=datetime.now(timezone.utc).isoformat(),
        status="reserved_not_run", model_outcomes_used=False, gpu_expansion_authorized=False,
        namespace=NAMESPACE, counts=COUNTS, files=files, candidate_counts={k:len(v) for k,v in candidates.items()},
        source_audit_sha256=digest(audit_path), grader_audit_sha256=digest(grader_path),
        historical_exposure_sha256=digest(output / "EXPOSURE.json"),
        grader_versions=grader["versions"], grader_source_sha256=grader["grader_source_sha256"],
        excluded_before_inference=dict(unresolved_gold_ids=sorted(grader_excluded),
            policy="Exclude missing boxed and symbolically unparsed gold before any model output; no after-result deletion. Report this restricted scope."),
        split_caveat=audit["provenance"]["split_caveat"],
        labels=dict(public_rosters="IDs and question hashes only", training_bank="Question and extracted gold", heldout_banks="Question only; no solution or answer fields"),
        required_before_gpu=["Pass development evidence gate", "Freeze model revisions, action and baseline protocols, seed streams, costs and statistical criteria", "Check exposure ledger for newer work and verify the unchanged source files"],
        interpretation="A fixed second-family reserve, not a model result or an official full-test benchmark score. Sampling is hash-ranked after declared exclusions; original split provenance and prior-exposure scope remain qualified.")
    write_json(output / "MANIFEST.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    args = p.parse_args()
    result = prepare(args.source, args.output, args.bank)
    print(json.dumps({key:result[key] for key in ("status", "counts", "candidate_counts", "files")}, indent=2))
