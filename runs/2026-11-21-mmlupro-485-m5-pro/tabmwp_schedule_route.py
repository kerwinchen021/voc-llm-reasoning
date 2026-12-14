"""Run verified schedule arithmetic before dispatching unresolved rows to a model."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from tabmwp_schedule_tool_development import propose
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc


NAME = "tabmwp-schedule-route-preflight"


def collect(pairs, subjects, fallback):
    started = perf_counter()
    proposals = [propose(problem.question) for problem, _ in pairs]
    parser_seconds = perf_counter() - started
    unresolved = [i for i, proposed in enumerate(proposals) if proposed is None]
    totals = dict(generated=0, submitted=0, decode_requests=0)
    rows = [None] * len(pairs)
    paths = {}
    if unresolved:
        remainder = fallback([pairs[i] for i in unresolved], [subjects[i] for i in unresolved])
        totals = {key: remainder[key] for key in totals}
        paths = dict(remainder["policy_paths"])
        for i, row in zip(unresolved, remainder["rows"], strict=True):
            assert (row["id"], row["seed"]) == (pairs[i][0].id, pairs[i][1])
            rows[i] = row
    solved = len(pairs) - len(unresolved)
    if solved:
        paths["schedule_cpu"] = dict(generated=0, submitted=0, decode_requests=0, seconds=parser_seconds)
        for i, ((problem, seed), result) in enumerate(zip(pairs, proposals, strict=True)):
            if result is None:
                continue
            value, rule = result
            answer = r"\boxed{" + str(value) + "}"
            correct = int(grade_answer(answer, problem.answer, problem.grader).correct)
            rows[i] = dict(id=problem.id, seed=seed, answer=answer, correct=correct,
                           entry_action="schedule_cpu", action="schedule_cpu", schedule_rule=rule)
    assert len(subjects) == len(rows) and all(row is not None for row in rows)
    assert all(value == sum(part[key] for part in paths.values()) for key, value in totals.items())
    return dict(**totals, rows=rows, policy_paths=paths, parser_seconds=parser_seconds,
                schedule_resolved=solved, fallback_rows=len(unresolved), seconds=perf_counter()-started)


def preflight(root):
    holdout = root / "tabmwp-schedule-tool-holdout"
    registration = holdout / "REGISTRATION.json"
    plan = json.loads(registration.read_text())
    action_audit = json.loads((holdout / "AUDIT.json").read_text())
    assert portable_voc.hash_file(registration) == action_audit["registration_sha256"]
    assert portable_voc.hash_file(Path(propose.__code__.co_filename)) == plan["frozen_action_sha256"]
    cohort = holdout / plan["cohort"]
    assert portable_voc.hash_file(cohort) == plan["cohort_sha256"]
    rows = list(map(json.loads, cohort.read_text().splitlines()))
    by_id, metadata = load_problems(DataConfig(source="jsonl", split="test", partition="all", limit=None, path=str(cohort)))
    index = {p.id: p for p in by_id}
    assert len(index) == len(rows) and metadata["sha256"] == plan["cohort_sha256"]
    requested = []

    def dry_fallback(pairs, subjects):
        metrics = dict(generated=3 * len(pairs), submitted=11 * len(pairs), decode_requests=len(pairs), seconds=0.)
        identity = [(problem.id, seed) for problem, seed in pairs]
        assert [problem.id for problem, _ in pairs] == [row["id"] for row in subjects]
        requested.extend(identity)
        outputs = [dict(id=key, seed=seed, action="dry_fallback", entry_action="dry_fallback")
                   for key, seed in identity]
        return dict(**metrics, rows=outputs, policy_paths={"dry_fallback": metrics})

    counts = Counter()
    for seed in (103303, 103307):
        for offset in range(0, len(rows), 8):
            subjects = rows[offset:offset+8]
            batch = [(index[row["id"]], seed) for row in subjects]
            receipt = collect(batch, subjects, dry_fallback)
            assert [(row["id"], row["seed"]) for row in receipt["rows"]] == [(p.id, s) for p, s in batch]
            assert receipt["generated"] == 3 * receipt["fallback_rows"]
            assert receipt["submitted"] == 11 * receipt["fallback_rows"]
            assert receipt["decode_requests"] == receipt["fallback_rows"]
            counts.update(resolved=receipt["schedule_resolved"], abstained=receipt["fallback_rows"],
                          all_cpu_batches=int(receipt["fallback_rows"] == 0),
                          mixed_batches=int(0 < receipt["fallback_rows"] < len(batch)),
                          cpu_correct=sum(row.get("correct", 0) for row in receipt["rows"]))
    assert counts["resolved"] == 2 * action_audit["proposed"]
    assert counts["cpu_correct"] == 2 * action_audit["correct"]
    assert counts["abstained"] == len(set(requested)) == 2 * action_audit["abstained"]
    assert counts["all_cpu_batches"] > 0 and counts["mixed_batches"] > 0
    result = dict(counts=counts, author_questions=len(rows), scope="Runtime preflight on the existing CPU action "
                  "holdout. Deterministic answers are real, fallback is simulated. Verify row order and the absence "
                  "of model token charges for the CPU branch. Run the real fallback before claiming model costs.",
                  registration_sha256=sha256(registration.read_bytes()).hexdigest(),
                  runner_sha256=portable_voc.hash_file(Path(__file__)), model_run=False)
    target = root / NAME
    target.mkdir(exist_ok=True)
    path = target / "AUDIT.json"
    next_path = path.with_suffix(".next")
    next_path.write_text(json.dumps(result, indent=2) + "\n")
    next_path.replace(path)
    print(dict(counts))


if __name__ == "__main__":
    preflight(Path(sys.argv[1]).resolve())
