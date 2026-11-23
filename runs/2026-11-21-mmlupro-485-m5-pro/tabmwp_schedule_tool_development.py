"""Measure exact schedule lookups and arithmetic on the author-train development bank."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from reserve_fresh_numeric_panels import CHOICES
from voc_baseline.grading import grade_answer, numeric_value
import portable_voc


NAME = "tabmwp-schedule-tool-development"
BANK = "tabmwp-author-train-development"
TIME = re.compile(r"(?<![\d.:])(1[0-2]|[1-9])[:.]([0-5]\d)\s*([ap])\.?m\.?(?!\w)", re.I)
COLUMNS = {
    "begin": "start", "begins": "start", "start": "start", "starts": "start",
    "end": "end", "ends": "end", "finish": "end", "finishes": "end",
    "arrive": "arrival", "arrives": "arrival", "arrival": "arrival",
    "depart": "departure", "departs": "departure", "departure": "departure",
}


@dataclass(frozen=True)
class Schedule:
    columns: tuple
    rows: dict
    question: str
    representation: str
    offered: frozenset


def minutes(match):
    hours, minute, marker = match.groups()
    return (int(hours) % 12 + 12 * (marker.casefold() == "p")) * 60 + int(minute)


def normalized(text):
    return re.sub(r"\s+", " ", text.casefold().replace("’", "'")).strip()


def parse(prompt):
    if CHOICES not in prompt:
        return None
    context, choices = prompt.rsplit(CHOICES, 1)
    lines = context.splitlines()
    if len(lines) < 4 or not lines[-2].startswith("Look at the following schedule. "):
        return None
    unit = lines[-1]
    if unit == "Give the selected time as minutes since midnight.":
        representation = "clock"
    elif unit == "Give the selected duration in minutes.":
        representation = "duration"
    else:
        return None
    question = normalized(lines[-2].removeprefix("Look at the following schedule. "))
    offered, suffix, tail = choices.partition(". Give the numerical value.")
    if not suffix or tail:
        return None
    raw_choices = offered.split(", ")
    try:
        values = frozenset(numeric_value(v) for v in raw_choices)
    except (ValueError, ZeroDivisionError):
        return None
    if len(values) != len(raw_choices) or len(values) < 2:
        return None
    rows, columns = {}, ()
    for line in lines[:-2]:
        if "|" not in line:
            continue
        name, *cells = [part.strip() for part in line.split("|")]
        key = normalized(name)
        if not key or key in rows:
            return None
        times = [TIME.fullmatch(cell) for cell in cells]
        if all(times):
            rows[key] = tuple(minutes(m) for m in times)
        elif not rows and not columns:
            columns = tuple(COLUMNS.get(normalized(v)) for v in cells)
            if any(v is None for v in columns) or len(set(columns)) != len(columns):
                return None
        else:
            return None
    if not rows or len({len(values) for values in rows.values()}) != 1:
        return None
    if columns and len(columns) != len(next(iter(rows.values()))):
        return None
    return Schedule(columns, rows, question, representation, values)


def mentioned(schedule):
    candidates = []
    for key in schedule.rows:
        label = key.removeprefix("the ")
        pattern = r"(?<!\w)" + re.escape(label) + r"(?!\w)"
        for match in re.finditer(pattern, schedule.question):
            candidates.append((match.start(), match.end(), key))
    spans = [item for item in candidates if not any(other[0] <= item[0] and item[1] <= other[1]
             and other[:2] != item[:2] for other in candidates)]
    if len({entry[:2] for entry in spans}) != len(spans):
        return ()
    return tuple(dict.fromkeys(entry[2] for entry in sorted(spans)))


def compute(schedule):
    q = schedule.question
    locations = mentioned(schedule)
    times = [minutes(m) for m in TIME.finditer(q)]
    vals = [schedule.rows[key] for key in locations]
    role = schedule.representation
    columns = schedule.columns
    if len(vals) == 1:
        row = vals[0]
        if columns and role == "clock" and (q.startswith("when ") or q.startswith("what time ")):
            verbs = {c for word, c in COLUMNS.items() if re.search(r"\b" + word + r"\b", q)}
            fields = [i for i, c in enumerate(columns) if c in verbs]
            if len(fields) == 1:
                return row[fields[0]], "named_table_column"
        if not columns and len(times) == 1 and "just missed" in q and "next" in q:
            departures = sorted(set(row))
            if len(departures) != len(row) or times[0] not in departures:
                return None
            later = [t for t in departures if t > times[0]]
            if later:
                return (later[0] - times[0] if role == "duration" else later[0]), "next_departure"
    if len(vals) != 2 or columns or len(times) > 1:
        return None
    origin, destination = vals
    if len(set(origin)) != len(origin) or len(set(destination)) != len(destination):
        return None
    connections = [(a, b) for a, b in zip(origin, destination, strict=True) if b >= a]
    if not connections:
        return None
    if role == "duration" and not times and "how long does it take" in q and " from " in q and " to " in q:
        deltas = {b - a for a, b in connections}
        if len(deltas) == 1 and len(connections) == len(origin):
            return next(iter(deltas)), "uniform_travel_duration"
    if role != "clock" or len(times) != 1:
        return None
    target = times[0]
    if ("wants to arrive" in q or "needs to arrive" in q) and ("get on" in q or "depart" in q):
        feasible = [a for a, b in connections if b == target]
        if len(feasible) == 1:
            return feasible[0], "departure_for_exact_arrival"
    if ("got on" in q or "gets on" in q or "leaves" in q) and ("get to" in q or "arrive" in q):
        feasible = [b for a, b in connections if a == target]
        if len(feasible) == 1:
            return feasible[0], "arrival_for_exact_departure"
    if "how soon can" in q and "get to" in q and " is at " in q:
        feasible = [b for a, b in connections if a >= target]
        if feasible:
            return min(feasible), "earliest_feasible_arrival"
    return None


def propose(question):
    schedule = parse(question)
    if schedule is None:
        return None
    solution = compute(schedule)
    if solution is not None and solution[0] in schedule.offered:
        return solution
    return None


def run(root):
    bank = root / BANK
    proof = bank / "EXPOSURE_AUDIT.json"
    selection = json.loads(proof.read_text())
    assert selection["model_run"] is False and selection["author_split_verified"] == "train"
    cohort = bank / selection["cohort"]
    assert not cohort.is_symlink() and portable_voc.hash_file(cohort) == selection["cohort_sha256"]
    entries = list(map(json.loads, cohort.read_text().splitlines()))
    assert len(entries) == selection["questions"]
    rules, kinds = defaultdict(Counter), defaultdict(Counter)
    records = []
    start = perf_counter()
    for item in entries:
        assert item["id"].startswith("tabmwp:train:") and item["source_split"] == "train"
        result = propose(item["question"])
        records.append((item, result))
    wall = perf_counter() - start
    for item, result in records:
        category = kinds[item["representation"]]
        category["questions"] += 1
        if result is None:
            continue
        value, rule = result
        hit = int(grade_answer(r"\boxed{" + str(value) + "}", item["answer"], item["grader"]).correct)
        rules[rule].update(proposed=1, correct=hit)
        category.update(proposed=1, correct=hit)
    observations = dict(by_representation=kinds, by_rule=rules, questions=len(entries),
        proposed=sum(v["proposed"] for v in rules.values()), correct=sum(v["correct"] for v in rules.values()),
        cpu_seconds=wall, model_run=False, cohort_sha256=selection["cohort_sha256"],
        source_sha256={str(p.relative_to(root)): portable_voc.hash_file(p) for p in (cohort, proof)},
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Exploratory action diagnostic on author-train TabMWP only. Parse exact schedule tables, "
              "align the same service across rows, and abstain on unsupported or ambiguous cases. "
              "Proposals use question text alone; author labels are applied after all proposals. "
              "Runtime covers the parsed calculation and selection, excluding any model fallback.")
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    temporary = folder / "AUDIT.next"
    temporary.write_text(json.dumps(observations, indent=2) + "\n")
    temporary.replace(folder / "AUDIT.json")
    print(json.dumps({k: observations[k] for k in ("proposed", "correct", "by_rule", "by_representation", "cpu_seconds")},
                     indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
