"""Score paired controller and baseline JSONL runs on a frozen question cohort."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from grading import grade_answer
from select_math500 import REVISION, digest, load_rows, problem_id


REQUIRED = (
    "problem_id", "method", "seed", "final_answer", "generated_tokens",
    "input_tokens", "wall_seconds", "model_revision", "policy_version",
)
METRICS = ("accuracy", "generated_tokens", "input_tokens", "total_tokens",
           "wall_seconds", "controller_seconds", "tool_calls", "tool_seconds")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError("%s:%d: invalid JSON" % (path, line_number)) from exc


def load_gold(path, grader):
    if grader == "math":
        rows = load_rows(path)
        return {problem_id(row): row["answer"] for row in rows}
    if not path:
        raise ValueError("--dataset-jsonl is required for numeric grading")
    rows = list(read_jsonl(path))
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate gold IDs")
    return {row["id"]: row["answer"] for row in rows}


def nonnegative(value, field, integer=False):
    if integer and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(field + " must be a nonnegative integer")
    if not integer and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ValueError(field + " must be a nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(field + " must be finite and nonnegative")
    return value


def validate_and_grade(row, gold, grader):
    missing = [key for key in REQUIRED if key not in row]
    if missing:
        raise ValueError("Missing run fields: " + ", ".join(missing))
    if row["problem_id"] not in gold:
        raise ValueError("Unknown problem ID: " + str(row["problem_id"]))
    for key in ("problem_id", "method", "final_answer", "model_revision", "policy_version"):
        if not isinstance(row[key], str) or (key != "final_answer" and not row[key]):
            raise ValueError(key + " must be a string")
    nonnegative(row["seed"], "seed", integer=True)
    for key in ("generated_tokens", "input_tokens"):
        nonnegative(row[key], key, integer=True)
    nonnegative(row["wall_seconds"], "wall_seconds")
    for key in ("controller_seconds", "tool_seconds"):
        row.setdefault(key, 0.0)
        nonnegative(row[key], key)
        if row[key] > row["wall_seconds"]:
            raise ValueError(key + " exceeds wall_seconds")
    row.setdefault("tool_calls", 0)
    nonnegative(row["tool_calls"], "tool_calls", integer=True)
    row.setdefault("actions", [])
    if not isinstance(row["actions"], list) or not all(isinstance(x, str) for x in row["actions"]):
        raise ValueError("actions must be a list of strings")
    grade = grade_answer(row["final_answer"], gold[row["problem_id"]], grader)
    if grade.status == "unresolved_gold":
        raise ValueError("Could not parse official gold answer for " + row["problem_id"])
    result = dict(row)
    result["correct"] = int(grade.correct)
    result["grade_status"] = grade.status
    result["prediction"] = grade.prediction or ""
    result["total_tokens"] = row["input_tokens"] + row["generated_tokens"]
    return result


def aggregate(attempts, selected):
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    methods = set()
    model_revisions = set()
    versions = defaultdict(set)
    for row in attempts:
        key = (row["method"], row["problem_id"], row["seed"])
        if key in seen:
            raise ValueError("Duplicate method/problem/seed: " + str(key))
        seen.add(key)
        grouped[row["method"]][row["problem_id"]].append(row)
        methods.add(row["method"])
        model_revisions.add(row["model_revision"])
        versions[row["method"]].add(row["policy_version"])
    if len(model_revisions) != 1:
        raise ValueError("Methods use different reasoner model revisions")
    if any(len(values) != 1 for values in versions.values()):
        raise ValueError("A method has multiple policy versions")
    if not methods:
        raise ValueError("No run records")
    reference = None
    for method in sorted(methods):
        keys = {(row["problem_id"], row["seed"]) for rows in grouped[method].values() for row in rows}
        if {problem for problem, _ in keys} != set(selected):
            raise ValueError(method + " does not cover the selected question IDs exactly")
        if reference is None:
            reference = keys
        elif keys != reference:
            raise ValueError(method + " does not have the same question/seed pairs")
    per_question = {}
    summaries = {}
    for method in sorted(methods):
        per_question[method] = {}
        for question in selected:
            rows = grouped[method][question]
            per_question[method][question] = {
                metric: mean(row["correct"] if metric == "accuracy" else row[metric] for row in rows)
                for metric in METRICS
            }
        summaries[method] = {
            "questions": len(selected),
            "attempts": len(reference),
            "model_revision": next(iter(model_revisions)),
            "policy_version": next(iter(versions[method])),
            **{metric: mean(per_question[method][question][metric] for question in selected)
               for metric in METRICS},
        }
    return per_question, summaries


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * fraction)]


def compare(per_question, selected, baseline, candidate, resamples=2000):
    base = [per_question[baseline][question] for question in selected]
    new = [per_question[candidate][question] for question in selected]

    def stats(indices):
        b = {key: mean(base[i][key] for i in indices) for key in ("accuracy", "generated_tokens", "total_tokens", "wall_seconds")}
        n = {key: mean(new[i][key] for i in indices) for key in b}
        return {
            "accuracy_delta_pp": 100 * (n["accuracy"] - b["accuracy"]),
            "generated_token_savings_pct": 100 * (1 - n["generated_tokens"] / b["generated_tokens"]) if b["generated_tokens"] else None,
            "total_token_savings_pct": 100 * (1 - n["total_tokens"] / b["total_tokens"]) if b["total_tokens"] else None,
            "wall_time_savings_pct": 100 * (1 - n["wall_seconds"] / b["wall_seconds"]) if b["wall_seconds"] else None,
        }

    point = stats(range(len(selected)))
    rng = random.Random(20261130)
    draws = [stats([rng.randrange(len(selected)) for _ in selected]) for _ in range(resamples)]
    intervals = {}
    for key in point:
        values = [draw[key] for draw in draws if draw[key] is not None]
        intervals[key] = [percentile(values, 0.025), percentile(values, 0.975)] if values else None
    return {"baseline": baseline, "candidate": candidate, "paired_questions": len(selected),
            "point": point, "bootstrap_95_ci": intervals}


def score(dataset_jsonl, selected_ids, runs, grader, baseline=None):
    selected = Path(selected_ids).read_text(encoding="utf-8").splitlines()
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Selected question IDs must be nonempty and distinct")
    gold = load_gold(dataset_jsonl, grader)
    if not set(selected) <= set(gold):
        raise ValueError("Selected IDs are absent from the gold dataset")
    attempts = [validate_and_grade(dict(row), gold, grader) for row in read_jsonl(runs)]
    if any(row["problem_id"] not in selected for row in attempts):
        raise ValueError("Run records contain questions outside the selected cohort")
    per_question, summaries = aggregate(attempts, selected)
    if baseline and baseline not in summaries:
        raise ValueError("Baseline method is absent: " + baseline)
    comparisons = [compare(per_question, selected, baseline, method)
                   for method in sorted(summaries) if method != baseline] if baseline else []
    return attempts, {
        "grader": grader,
        "dataset_revision": REVISION if grader == "math" else None,
        "selected_ids_sha256": digest(selected),
        "runs_sha256": hashlib.sha256(Path(runs).read_bytes()).hexdigest(),
        "methods": summaries,
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-jsonl", help="Pinned MATH-500 rows or numeric gold JSONL")
    parser.add_argument("--selected-ids", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, help="One JSONL containing every method on identical problem/seed pairs")
    parser.add_argument("--grader", choices=("math", "numeric"), default="math")
    parser.add_argument("--baseline", help="Exact method name used for paired comparisons")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    attempts, report = score(args.dataset_jsonl, args.selected_ids, args.runs, args.grader, args.baseline)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(REQUIRED) + ["controller_seconds", "tool_calls", "tool_seconds", "actions",
                               "correct", "grade_status", "prediction", "total_tokens"]
    with (args.out_dir / "per_attempt.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in attempts:
            writer.writerow({**row, "actions": json.dumps(row["actions"])})
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"questions": len(Path(args.selected_ids).read_text().splitlines()),
                      "methods": list(report["methods"]), "out_dir": str(args.out_dir)}))


if __name__ == "__main__":
    main()
