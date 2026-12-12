"""Check paired coverage and summarize the scored MATH-500 replication offline."""

import argparse
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results/v68-random-stop-replication/test/report/per_attempt.csv"
V68, RANDOM, FULL = "voc_token_first", "random_stop", "no_early_exit"
SEEDS = {"103303", "103307"}


class Attempt(NamedTuple):
    correct: int
    tokens: int
    seconds: float
    stopped: bool
    prediction: str


def pair_attempts(rows):
    """Require each policy exactly once for every question and seed."""
    policies = {V68: {}, RANDOM: {}, FULL: {}}
    questions, revisions = set(), set()
    for row in rows:
        question, seed = row["problem_id"], row["seed"]
        key = question, seed
        method = row["method"]
        if not question or seed not in SEEDS or method not in policies:
            raise ValueError(f"Unexpected question, seed or method {key} {method}")
        if key in policies[method]:
            raise ValueError(f"Duplicate attempt {key} {method}")
        questions.add(question)
        revisions.add(row["model_revision"])
        correct = int(row["correct"])
        tokens, seconds = int(row["generated_tokens"]), float(row["wall_seconds"])
        actions = json.loads(row["actions"])
        if correct not in (0, 1) or tokens < 0 or seconds < 0 or not isfinite(seconds):
            raise ValueError(f"Invalid score or cost {key} {method}")
        if not isinstance(actions, list) or (method == FULL and "STOP" in actions):
            raise ValueError(f"Invalid actions {key} {method}")
        policies[method][key] = Attempt(correct, tokens, seconds, "STOP" in actions, row["prediction"])

    if len(questions) != 123 or len(revisions) != 1 or not all(revisions):
        raise ValueError("Expected 123 questions and one shared model revision")
    expected = {(q, s) for q in questions for s in SEEDS}
    for method, attempts in policies.items():
        missing = expected - attempts.keys()
        if missing:
            raise ValueError(f"Missing {method} attempt {min(missing)}")
    return policies


def summarize(rows):
    policies = pair_attempts(rows)
    n = len(policies[FULL])
    lines = ["Policy             Correct   Accuracy   Mean generated tokens   Mean wall seconds"]
    stats = {}
    for method, attempts in policies.items():
        runs = attempts.values()
        hits = sum(a.correct for a in runs)
        tokens = fmean(a.tokens for a in runs)
        seconds = fmean(a.seconds for a in runs)
        stats[method] = hits, tokens, seconds
        lines.append(f"{method:<18} {hits:3}/{n}   {hits/n:8.2%}   {tokens:21.2f}   {seconds:17.3f}")

    lines.append("\nMean differences per attempt (accuracy in percentage points)")
    for left, right in ((V68, RANDOM), (V68, FULL), (RANDOM, FULL)):
        hits, tokens, seconds = stats[left]
        h, t, s = stats[right]
        lines.append(f"{left} minus {right}  {(hits-h)/n*100:+.2f} pp  "
                     f"{tokens-t:+.2f} tokens  {seconds-s:+.2f} s")

    lines.append("\nActual STOPs compared with continuing on the same problem and seed")
    full = policies[FULL]
    for method in (V68, RANDOM):
        stops = {k: a for k, a in policies[method].items() if a.stopped}
        outcomes = Counter((a.correct, full[k].correct) for k, a in stops.items())
        lines.append(f"{method}  {len(stops)} STOPs  {outcomes[1, 0]} gained  "
                     f"{outcomes[0, 1]} lost  {outcomes[1, 1]} both correct  "
                     f"{outcomes[0, 0]} both wrong")
        if method == V68 and outcomes[0, 1]:
            key = min(k for k, a in stops.items() if a.correct < full[k].correct)
            lines.append(f"  Lost case  {key[0]}  seed {key[1]}  "
                         f"v68 predicted {stops[key].prediction!r}  full predicted {full[key].prediction!r}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Path to the scored per_attempt.csv")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as stream:
        print(summarize(csv.DictReader(stream)))
