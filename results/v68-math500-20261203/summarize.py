"""Validate paired runs and render the MATH-500 report after scoring."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


METHODS = ["voc_balanced", "voc_accuracy_first", "voc_token_first", "no_early_exit",
           "fixed_cap_256", "confidence_w16_p90"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    methods = ["voc_balanced", "no_early_exit", "fixed_cap_256", "confidence_w16_p90"] if args.dev else METHODS
    seeds = [103303] if args.dev else [103303, 103307]
    questions = [json.loads(line)["problem_id"] for line in (directory / "questions.jsonl").read_text().splitlines()]
    assert len(set(questions)) == len(questions) == (2 if args.dev else 50)
    raw = (directory / "runs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = {(m, q, s) for m in methods for q in questions for s in seeds}
    assert len(rows) == len(expected) and {(r["method"], r["problem_id"], r["seed"]) for r in rows} == expected
    hashes = defaultdict(set)
    by_method = defaultdict(Counter)
    counts_by_method = Counter()
    devices = set()
    for row in rows:
        hashes[row["problem_id"], row["seed"]].add(row["think_sha"])
        by_method[row["method"]][row["action"]] += 1
        counts_by_method[row["method"]] += 1
        devices.add(row["device"])
        assert row["generated_tokens"] == row["think_tokens"] + row["answer_tokens"] + row["exit_tokens"]
    assert len(devices) == 1
    mismatches = sum(len(values) != 1 for values in hashes.values())
    if mismatches:
        raise ValueError(f"{mismatches} question/seed pairs have mismatched thinking samples")
    summary = json.loads((directory / "report/summary.json").read_text())
    assert summary["runs_sha256"] == hashlib.sha256(raw).hexdigest()
    assert set(summary["methods"]) == set(methods)
    print(f"Verified {len(rows)} rows and {len(hashes)} matched question/seed pairs.")
    lines = [
        "# v68 on MATH-500" + (" (development smoke)" if args.dev else " (frozen 50-question holdout)"),
        "",
        f"{len(questions)} unique questions, seeds {', '.join(map(str,seeds))}, {len(rows)} real model runs. "
        f"Device and precision: {next(iter(devices))}. Reasoner: Qwen3-0.6B. "
        f"All {len(hashes)} question/seed pairs shared their thinking sample across methods.",
        "",
        "| Method | Correct attempts | Accuracy | Generated tokens/q | Input + generated tokens/q | Wall s/q | Controller s/q | Learned or confidence STOPs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in methods:
        d = summary["methods"][name]
        n = counts_by_method[name]
        lines.append(f"| {name} | {round(d['accuracy'] * n)}/{n} | {100*d['accuracy']:.1f}% | {d['generated_tokens']:.2f} | "
                     f"{d['total_tokens']:.2f} | {d['wall_seconds']:.3f} | {d['controller_seconds']:.4f} | {by_method[name]['stop']}/{n} |")
    if not args.dev:
        lines += ["", "### Paired comparison against no early exit", "",
                  "The intervals use paired question bootstraps. Positive cost savings mean the candidate used less compute.",
                  "", "| Method | Accuracy difference (pp, 95% CI) | Generated token savings (%, 95% CI) | Wall time savings (%, 95% CI) |",
                  "| --- | ---: | ---: | ---: |"]
        for comp in summary["comparisons"]:
            cells = []
            for key in ("accuracy_delta_pp", "generated_token_savings_pct", "wall_time_savings_pct"):
                lo, hi = comp["bootstrap_95_ci"][key]
                cells.append(f"{comp['point'][key]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append(f"| {comp['candidate']} | " + " | ".join(cells) + " |")
    lines += ["", "[Per-attempt scores](report/per_attempt.csv) · [Machine-readable summary](report/summary.json)", ""]
    (directory / "RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
