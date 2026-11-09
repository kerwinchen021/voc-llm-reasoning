"""Regrade saved MATH-500 final answers against the pinned test split on CPU."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path

from scripts.audit_compare_study import audit_collection
from scripts.report_math500 import baseline_rows, check_protocol, read_json
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl


DATA_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"


def audit(baseline_dir, comparison_dir, test_jsonl):
    baseline = read_json(baseline_dir, "manifest.json")
    comparison, states, rollouts, _ = audit_collection(comparison_dir, "compare")
    ids = check_protocol(baseline, comparison)
    baseline_rows(baseline_dir, baseline, ids)
    version = importlib.metadata.version("math-verify")
    if version != baseline["versions"]["math-verify"]:
        raise ValueError("Install the recorded math-verify version before regrading")
    raw = test_jsonl.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("MATH-500 test file differs from the study snapshot")
    official = {}
    for line in raw.splitlines():
        item = json.loads(line)
        official["math500:" + item["unique_id"]] = item
    for state in states:
        item = state["state"]
        if item["question"] != official[item["problem_id"]]["problem"]:
            raise ValueError(f"Question differs from MATH-500: {item['problem_id']}")

    counts = {}
    for name, rows in (("fixed_budget", read_jsonl(baseline_dir / "records.jsonl")),
                       ("paired_actions", rollouts)):
        outcomes = Counter()
        for row in rows:
            item = official[row["problem_id"]]
            if name == "fixed_budget" and (row["gold"] != item["answer"] or row["question"] != item["problem"]):
                raise ValueError(f"Reference differs from MATH-500: {row['problem_id']}")
            if row["answer"] is None:
                expected = (False, "premature_eos", None)
            else:
                grade = grade_answer(row["answer"]["text"], item["answer"], "math")
                expected = (grade.correct, grade.status, grade.prediction)
            if (row["correct"], row["status"], row.get("prediction")) != expected:
                raise ValueError(f"Grade replay differs for {name} on {row['problem_id']} with seed {row['seed']}")
            outcomes[row["status"]] += 1
        counts[name] = {"grade_checks": len(rows), "statuses": dict(outcomes)}
    return {"questions": len(ids), "math_verify": version, "test_jsonl_sha256": DATA_SHA256,
            "dataset_revision": baseline["dataset"]["resolved_revision"], "checks": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "comparison", "test-jsonl", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.baseline, args.comparison, args.test_jsonl)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
