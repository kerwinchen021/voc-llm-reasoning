"""Combine fixed-budget and frozen-policy runs on the same MATH-500 problems."""

import argparse
import csv
import json
import math
import tempfile
from pathlib import Path

from voc_controller.compare import comparison_input_hashes


def read_json(directory, filename):
    return json.loads((directory / filename).read_text())


def matching(left, right, label):
    if left is None or right is None or left != right:
        raise ValueError(f"Runs differ or lack {label}")


def check_protocol(baseline, comparison):
    configs = (baseline["config"], comparison["run_config"])
    cohorts = []
    for manifest, config in zip((baseline, comparison), configs):
        data = config["data"]
        if (manifest["status"] != "complete" or config["backend"] == "fixture"
                or config["purpose"] != "evaluation" or data["source"] != "math500"
                or data["split"] != "test" or data["partition"] != "all"):
            raise ValueError("Expected a completed MATH-500 test run")
        cohort = manifest["dataset"]["ids"]
        if not cohort or len(cohort) != len(set(cohort)):
            raise ValueError("Expected a nonempty set of unique problem IDs")
        cohorts.append(set(cohort))
    matching(cohorts[0], cohorts[1], "problem IDs")
    for key in ("answer_budget", "seeds", "sampling", "backend"):
        matching(configs[0].get(key), configs[1].get(key), key)
    for key in ("model_id", "resolved_revision", "chat_template_sha256", "dtype", "device"):
        matching(baseline["model"].get(key), comparison["model"].get(key), key)
    matching(baseline["model"].get("versions"), comparison["model"].get("versions"),
             "inference package versions")
    matching(baseline["dataset"].get("resolved_revision"),
             comparison["dataset"].get("resolved_revision"), "dataset revision")
    matching(baseline.get("prompt_template"), comparison.get("prompt_template"), "solver prompt")
    matching(baseline.get("versions", {}).get("math-verify"),
             comparison.get("versions", {}).get("math-verify"), "grader version")
    if comparison["purpose"] != "compare" or comparison["graders"] != ["math"]:
        raise ValueError("Expected a comparison using the math grader")
    return cohorts[0]


def baseline_rows(directory, manifest, ids):
    config = manifest["config"]
    budgets = config["reasoning_budgets"]
    expected = {(p, s, b) for p in ids for s in config["seeds"] for b in budgets}
    seen = set()
    totals = {b: [0, 0, 0.0] for b in budgets}
    with (directory / "records.jsonl").open() as records:
        for line in records:
            row = json.loads(line)
            key = (row["problem_id"], row["seed"], row["reasoning_budget"])
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate baseline record {key}")
            seen.add(key)
            if (row["fixture_only"] or row["grader"] != "math" or not row["cost"]["complete"]
                    or row["status"] not in ("ok", "invalid_answer", "premature_eos")
                    or type(row["correct"]) is not bool):
                raise ValueError(f"Incomplete baseline outcome for {key}")
            if row["status"] != "ok" and row["correct"]:
                raise ValueError(f"Invalid answer counted as correct for {key}")
            cells = totals[row["reasoning_budget"]]
            cells[0] += int(row["correct"])
            cells[1] += row["cost"]["generated_tokens"]
            cells[2] += row["cost"]["solver_s"]
    if seen != expected:
        raise ValueError("Baseline records do not cover every planned problem/seed/budget")
    n = len(ids) * len(config["seeds"])
    return [point(f"CoT {b}", "fixed-budget CoT", len(ids), correct / n, tokens / n, seconds / n)
            for b, (correct, tokens, seconds) in totals.items()]


def point(method, family, questions, accuracy, tokens, seconds, tool_calls=0, tool_s=0, controller_s=0):
    costs = (tokens, seconds, tool_calls, tool_s, controller_s)
    if not 0 <= accuracy <= 1 or not all(math.isfinite(cost) and cost >= 0 for cost in costs):
        raise ValueError(f"Invalid score or cost for {method}")
    return dict(method=method, family=family, questions=questions, accuracy=accuracy,
                mean_generated_tokens=tokens, mean_solver_seconds=seconds,
                mean_tool_calls=tool_calls, mean_tool_seconds=tool_s, mean_controller_seconds=controller_s)


def policy_rows(directory, manifest, ids):
    summary = read_json(directory, "summary.json")
    matching(summary.get("inputs_sha256"), comparison_input_hashes(directory), "comparison inputs")
    if (not summary["score_ready_for_reporting"] or summary["fixture_only"]
            or summary["saved_questions"] != len(ids) or summary["planned_questions"] != len(ids)):
        raise ValueError("Comparison summary is incomplete")
    with (directory / "states.jsonl").open() as file:
        observed = [json.loads(line)["state"]["problem_id"] for line in file]
    if len(observed) != len(ids) or set(observed) != ids:
        raise ValueError("Comparison states do not match the declared cohort")
    frozen = manifest["frozen_models"]
    rows = []
    for record in summary["policies"]:
        name = record["name"]
        if record["questions"] != len(ids):
            raise ValueError(f"Wrong question count for {name}")
        rows.append(point(name, frozen.get(name, {}).get("family", "fixed action"), len(ids),
                          record["accuracy"], record["mean_full_generated_tokens"],
                          record["mean_full_solver_s"], record["mean_tool_calls"],
                          record["mean_tool_s"], record["mean_controller_s"]))
    names = {row["method"] for row in rows}
    if len(names) != len(rows) or not set(frozen) <= names or "CONTINUE_ELSE_STOP" not in names:
        raise ValueError("Missing or duplicate policy summary")
    return rows


def draw(rows, destination, show_latency):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ["mean_generated_tokens"] + (["mean_solver_seconds"] if show_latency else [])
    fig, grid = plt.subplots(1, len(fields), figsize=(5 * len(fields) + 2, 4.6), sharey=True, squeeze=False)
    axes = grid[0]
    try:
        for index, row in enumerate(rows):
            for axis, field in zip(axes, fields):
                axis.scatter(row[field], row["accuracy"] * 100, s=55,
                             color=plt.cm.tab20(index % 20), marker="s" if row["family"] == "fixed-budget CoT" else "o",
                             label=row["method"])
        axes[0].set(xlabel="Generated tokens per problem", ylabel="Answer accuracy (%)")
        if show_latency:
            axes[1].set_xlabel("Solver seconds per problem")
        for axis in axes:
            axis.grid(alpha=0.2)
        fig.suptitle(f"MATH-500 | {rows[0]['questions']} problems")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
        fig.tight_layout()
        fig.savefig(destination, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def report(baseline_dir, comparison_dir, output):
    baseline = read_json(baseline_dir, "manifest.json")
    comparison = read_json(comparison_dir, "manifest.json")
    ids = check_protocol(baseline, comparison)
    rows = baseline_rows(baseline_dir, baseline, ids) + policy_rows(comparison_dir, comparison, ids)
    if output.exists():
        raise FileExistsError(f"Choose a new report directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        destination = Path(tmp) / "report"
        destination.mkdir()
        with (destination / "methods.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        baseline_gpu = baseline["model"].get("gpu_name")
        comparison_gpu = comparison["model"].get("gpu_name")
        show_latency = bool(baseline_gpu and baseline_gpu == comparison_gpu)
        draw(rows, destination / "accuracy_cost.png", show_latency)
        provenance = dict(dataset_revision=baseline["dataset"]["resolved_revision"],
                          model_revision=baseline["model"]["resolved_revision"],
                          baseline=str(baseline_dir.resolve()), comparison=str(comparison_dir.resolve()),
                          questions=len(ids), comparison_repeats=comparison["settings"]["repeats"],
                          math_verify=baseline["versions"]["math-verify"],
                          baseline_gpu=baseline_gpu, comparison_gpu=comparison_gpu,
                          latency_panel=show_latency)
        (destination / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
        destination.rename(output)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("baseline", "comparison", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    for row in report(args.baseline, args.comparison, args.output):
        print(f"{row['method']}: {100 * row['accuracy']:.2f}% | {row['mean_generated_tokens']:.1f} tokens")
