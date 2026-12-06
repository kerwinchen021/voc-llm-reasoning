"""Audit and report the frozen randomized-stopping comparison after all rows are scored."""

import argparse
import csv
import importlib.util
import itertools
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


HERE = Path(__file__).resolve().parent
previous_analysis = HERE.parent / "v68-fixed-budget-transfer" / "analyze.py"
spec = importlib.util.spec_from_file_location("matched_budget", previous_analysis)
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)

VOC, RANDOM, FULL = "voc_token_first", "random_stop", "no_early_exit"
METHODS = (VOC, RANDOM, FULL)
NAMES = {VOC: "v68 token-first", RANDOM: "Random stopping", FULL: "Full 512-token policy"}
SEEDS = (103303, 103307)
DRAWS = 20_000
BOOTSTRAP_SEED = 20261205


def key(row):
    return row["problem_id"], int(row["seed"]), row["method"]


def audit_schedule(directory, ids):
    plan = matched.read_json(directory / "plan.json")
    planned = {key(r): r["stop_depth"] for r in plan}
    expected = set(itertools.product(ids, SEEDS, METHODS))
    if len(plan) != len(expected) or set(planned) != expected:
        raise ValueError("Plan has missing, duplicated or unexpected assignments")
    raw = {key(r): r for r in map(json.loads, (directory / "runs.jsonl").read_text().splitlines())}
    with (directory / "report/per_attempt.csv").open(newline="") as stream:
        grades = {key(r): int(r["correct"]) for r in csv.DictReader(stream)}
    for attempt, depth in planned.items():
        q, seed, method = attempt
        row = raw[attempt]
        t, action = row["answer_tokens"], row["action"]
        if depth is not None and (method != RANDOM or type(depth) is not int or not 0 < depth < 512):
            raise ValueError(f"Invalid scheduled depth for {attempt}: {depth}")
        if (row["assigned_stop_depth"] != depth or not 0 <= t <= 512 or t != row["stop_at"]
                or action not in {"stop", "cap", "natural_end"} or (action == "cap") != (t == 512)
                or action == "stop" and not row["forced_exit"]):
            raise ValueError(f"Invalid action or assigned depth for {attempt}")
        if method == FULL and action == "stop":
            raise ValueError(f"No-early-exit reference stopped early for {attempt}")
        if method == RANDOM:
            if depth is not None:
                if (action, t) != ("stop", depth) and not (action == "natural_end" and t < depth):
                    raise ValueError(f"Random policy did not honor its scheduled STOP for {attempt}")
            elif action == "stop":
                raise ValueError(f"Unscheduled random STOP for {attempt}")
            # Until a planned STOP fires, the random arm follows exactly the reference implementation.
            if action != "stop":
                full = raw[q, seed, FULL]
                fields = ("action", "answer_tokens", "final_answer", "text", "forced_exit", "generated_tokens")
                if any(row[field] != full[field] for field in fields):
                    raise ValueError(f"Random and full baseline paths diverged without a STOP for {attempt}")
    return raw, grades


def outcomes(pairs):
    pairs = list(pairs)
    return {
        "pairs": len(pairs),
        "wins": pairs.count((1, 0)), "losses": pairs.count((0, 1)),
        "both_correct": pairs.count((1, 1)), "both_incorrect": pairs.count((0, 0)),
    }


def paired_contrasts(data):
    """One bootstrap sampling unit is a complete question, with both seeds and all methods."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, 100, size=(DRAWS, 100))
    result = {}
    for candidate, reference in ((VOC, RANDOM), (VOC, FULL), (RANDOM, FULL)):
        a, b = data[candidate], data[reference]
        # Subtract correctness inside the pair so integer and half-integer differences stay exact.
        per_question = np.column_stack((a[:, 0] - b[:, 0], a[:, 1], b[:, 1], a[:, 2] - b[:, 2]))

        def metrics(means):
            gen_c, gen_r = means[..., 1], means[..., 2]
            return np.stack((100 * means[..., 0], gen_c - gen_r, 100 * (gen_r - gen_c) / gen_c,
                             means[..., 3]), axis=-1)

        point = metrics(per_question.mean(axis=0))
        # Chunk to limit temporary memory use during indexing.
        bootstrap = np.concatenate([metrics(per_question[ix].mean(axis=1)) for ix in np.array_split(draws, 40)])
        lo, hi = np.percentile(bootstrap, [2.5, 97.5], axis=0)
        names = ("accuracy_delta_pp", "generated_token_delta", "reference_minus_candidate_token_pct",
                 "wall_seconds_delta")
        result[f"{candidate}_vs_{reference}"] = {
            name: {"estimate": float(point[i]), "ci95": [float(lo[i]), float(hi[i])]}
            for i, name in enumerate(names)
        }
    return result


def format_ci(stat):
    low, high = stat["ci95"]
    return f"{stat['estimate']:+.2f} [{low:+.2f}, {high:+.2f}]"


def report(root):
    directory = root / "test"
    calibration_path = root / "dev/calibration.json"
    if not calibration_path.is_file():
        raise ValueError("Development calibration must be frozen before test analysis")
    ids, data, summary, device = matched.load_stage(directory, 100, METHODS)
    if set(ids) & set((root / "dev/ids.txt").read_text().splitlines()):
        raise ValueError("Development questions overlap the test set")
    raw, grades = audit_schedule(directory, ids)
    methods = {}
    for m in METHODS:
        attempts = [(q, s, m) for q in ids for s in SEEDS]
        stops = [k for k in attempts if raw[k]["action"] == "stop"]
        depths = [raw[k]["answer_tokens"] for k in stops]
        methods[m] = {
            **summary["methods"][m],
            "correct": sum(grades[k] for k in attempts),
            "generated_token_sum": sum(raw[k]["generated_tokens"] for k in attempts),
            "scheduled_stops": sum(raw[k]["assigned_stop_depth"] is not None for k in attempts),
            "realized_stops": len(stops),
            "mean_stop_depth": mean(depths) if depths else None,
            "median_stop_depth": median(depths) if depths else None,
            "stopped_vs_full": outcomes((grades[q, s, m], grades[q, s, FULL]) for q, s, _ in stops),
        }
    paired = paired_contrasts(data)
    primary = paired[f"{VOC}_vs_{RANDOM}"]
    vt = methods[VOC]["generated_token_sum"]
    rt = methods[RANDOM]["generated_token_sum"]
    budget_ok = 20 * abs(rt - vt) <= vt
    low, high = primary["accuracy_delta_pp"]["ci95"]
    supported = budget_ok and low > 0
    if not budget_ok:
        conclusion = "The observed token gap exceeded the prespecified 5% tolerance, so the matched-cost comparison is inconclusive."
    elif supported:
        conclusion = "The two policies met the cost tolerance, and the paired interval supports higher accuracy for learned stopping on these questions."
    elif high < 0:
        conclusion = "The two policies met the cost tolerance, and the paired interval favors this randomized policy."
    else:
        conclusion = "The two policies met the cost tolerance. The paired accuracy interval includes zero, so the observed difference is inconclusive."
    discordant = outcomes((grades[q, s, VOC], grades[q, s, RANDOM]) for q in ids for s in SEEDS)
    result = {
        "device": device, "question_count": len(ids), "seeds": SEEDS, "methods": methods,
        "primary_comparison": f"{VOC}_vs_{RANDOM}", "paired_contrasts": paired,
        "primary_paired_outcomes": discordant, "budget_matched": budget_ok,
        "learned_stopping_advantage_supported": supported, "conclusion": conclusion,
        "test_ids_sha256": summary["selected_ids_sha256"], "runs_sha256": summary["runs_sha256"],
        "plan_sha256": matched.digest((directory / "plan.json").read_bytes()),
        "calibration_sha256": matched.digest(calibration_path.read_bytes()),
        "bootstrap": {"unit": "question", "interval": "percentile", "draws": DRAWS, "seed": BOOTSTRAP_SEED},
    }
    matched.freeze_json(directory / "comparison.json", result)
    lines = [
        "# Does v68 choose useful stopping points?", "",
        "Each of 100 new MATH-500 questions was run with two paired seeds on three frozen policies. "
        "All policies could use 512 answer tokens. Random stopping assigned development-derived depths "
        "before inference, independently of the question text and generated state.", "",
        "| Policy | Correct / attempts | Accuracy | Generated tokens / attempt | Input + generated tokens / attempt | Wall s / attempt | Controller s / attempt |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in METHODS:
        s = methods[m]
        lines.append(f"| {NAMES[m]} | {s['correct']}/{s['attempts']} | {s['accuracy']:.1%} | "
                     f"{s['generated_tokens']:.2f} | {s['total_tokens']:.2f} | {s['wall_seconds']:.3f} | "
                     f"{s['controller_seconds']:.4f} |")
    lines += [
        "", "## Primary paired result", "",
        "| Difference | Estimate [95% interval] |", "| --- | ---: |",
        f"| v68 minus random accuracy (percentage points) | {format_ci(primary['accuracy_delta_pp'])} |",
        f"| v68 minus random generated tokens per attempt | {format_ci(primary['generated_token_delta'])} |",
        f"| Random minus v68 generated tokens (% of v68) | {format_ci(primary['reference_minus_candidate_token_pct'])} |",
        f"| v68 minus random wall seconds per attempt | {format_ci(primary['wall_seconds_delta'])} |", "",
        f"Only v68 was correct on {discordant['wins']} paired attempts and only random stopping on {discordant['losses']}. "
        f"Both were correct on {discordant['both_correct']} and both missed on {discordant['both_incorrect']}.", "",
        conclusion, "",
        "The cost gate uses the observed ratio of mean generated tokens (random divided by v68) from 0.95 through 1.05. "
        "All intervals resample 100 whole questions 20,000 times, retaining both seeds and all policies. "
        f"End-to-end wall time includes policy overhead on {device}.", "",
        "## Secondary comparison with early exit disabled", "",
        "| Policy minus full 512 | Accuracy difference, pp [95% interval] | Generated-token difference per attempt [95% interval] | Wall seconds difference per attempt [95% interval] |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m in (VOC, RANDOM):
        stats = paired[f"{m}_vs_{FULL}"]
        lines.append(f"| {NAMES[m]} | {format_ci(stats['accuracy_delta_pp'])} | "
                     f"{format_ci(stats['generated_token_delta'])} | {format_ci(stats['wall_seconds_delta'])} |")
    lines += [
        "", "## What happened on attempts that stopped?", "",
        "| Policy | Stops assigned in advance | Active STOPs | Mean / median STOP depth | Correct only with STOP | Correct only with full 512 | Tied |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in (VOC, RANDOM):
        s = methods[m]
        o = s["stopped_vs_full"]
        assigned = str(s["scheduled_stops"]) if m == RANDOM else "—"
        depth = f"{s['mean_stop_depth']:.1f} / {s['median_stop_depth']:.1f}" if s["realized_stops"] else "—"
        lines.append(f"| {NAMES[m]} | {assigned} | {s['realized_stops']} | {depth} | "
                     f"{o['wins']} | {o['losses']} | {o['both_correct'] + o['both_incorrect']} |")
    lines += [
        "", "The STOP table groups each policy's actual interventions and compares each with its own paired full-budget answer. "
        "Natural completion before a scheduled depth prevents that STOP. Subgroup counts describe these observed attempts. "
        "The primary conclusion concerns the two frozen policies under this random schedule, question sample and inference setup.", "",
        "[Protocol](../PROTOCOL.md) · [Development calibration](../dev/calibration.json) · "
        "[Frozen test schedule](plan.json) · [Per-attempt scores](report/per_attempt.csv) · "
        "[Machine-readable analysis](comparison.json)", "",
    ]
    matched.freeze(directory / "RESULTS.md", "\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    print(report(args.root)["conclusion"])
