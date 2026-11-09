"""Reconstruct the 50-question MATH-500 report from disjoint native evaluation runs."""

import argparse
import copy
import csv
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from scripts.report_math500 import baseline_rows, check_protocol, policy_rows
from scripts.run_math500_shard import IDS_SHA256, ordered_ids
from voc_baseline.config import load_config
from voc_baseline.inference import derived_seed
from voc_baseline.runner import summarize as summarize_baseline
from voc_controller.compare import summarize as summarize_comparison
from voc_controller.pipeline import read_jsonl, write_json
from voc_controller.state import State, eligible


def require(test, message):
    if not test:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def check_metrics(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"Invalid time/count: {name}")


def check_cost(row, phases):
    cost = row["cost"]
    require(not row["fixture_only"] and cost["complete"] and row["error"] is None, "Failed or synthetic outcome")
    require(row["status"] in ("ok", "invalid_answer", "premature_eos"), "Rejected outcome status")
    require(type(row["correct"]) is bool and (row["status"] == "ok" or not row["correct"]), "Invalid grade")
    for name, value in cost.items():
        if name != "complete":
            check_metrics(value, name)
    lengths = [len((row[key] or {}).get("token_ids", [])) for key in phases]
    require(cost["generated_tokens"] == sum(lengths), "Generated token count differs from saved tokens")


def signature(manifest, kind):
    common = ("source_sha256", "model", "python", "versions", "prompt_template", "cost_convention", "schema_version")
    baseline = ("config", "package_version", "platform")
    policy = ("run_config", "verification_protocol", "features", "downstream_policy", "graders",
              "frozen_models", "selection_protocol", "sealed_test_not_for_training")
    protocol = {k: manifest[k] for k in common + (baseline if kind == "baseline" else policy)}
    protocol["data_metadata"] = {k: v for k, v in manifest["dataset"].items() if k != "ids"}
    if kind == "comparison":
        protocol["settings"] = {k: v for k, v in manifest["settings"].items() if k != "run_config"}
    return protocol


def inspect_pair(baseline, comparison, expected):
    b, c = (read(directory, "manifest.json") for directory in (baseline, comparison))
    require(b["dataset"]["ids"] == c["dataset"]["ids"] == expected, "Missing, overlapping, or out-of-order questions")
    ids = check_protocol(b, c)
    require(b["config"]["seeds"] == [42] and b["config"]["reasoning_budgets"] == [256, 768] and
            b["config"]["answer_budget"] == 4096, "Unexpected fixed-budget profile")
    require(c["settings"]["repeats"] == 2 and c["sealed_test_not_for_training"], "Expected two frozen repeats")
    require(b["expected_attempts"] == b["attempts_written"] == 2 * len(ids), "Baseline attempt count mismatch")
    require(b["config_sha256"] == hashlib.sha256(json.dumps(b["config"], sort_keys=True).encode()).hexdigest(),
            "Baseline config hash mismatch")
    baseline_rows(baseline, b, ids)
    policy_rows(comparison, c, ids)
    fixed_rows = read_jsonl(baseline / "records.jsonl")
    states = read_jsonl(comparison / "states.jsonl")
    outcomes = read_jsonl(comparison / "rollouts.jsonl")
    require(not read_jsonl(comparison / "errors.jsonl"), "Policy run contains errors")
    require(c["counts"] == {"states": len(states), "rollouts": len(outcomes),
                            "checkpoint_errors": 0, "rollout_errors": 0}, "Policy counts mismatch")
    for key in ("setup_s", "run_wall_s"):
        check_metrics(b[key], key)
    check_metrics(c["comparison_wall_s"], "comparison_wall_s")
    questions = {}
    for row in fixed_rows:
        check_cost(row, ("reasoning", "answer"))
        pair = (row["question"], row["gold"])
        require(questions.setdefault(row["problem_id"], pair) == pair, "Conflicting baseline question or gold")
    require(sum(r["cost"]["solver_s"] for r in fixed_rows) <= b["run_wall_s"] + .001,
            "Baseline solver times exceed measured serial run duration")
    state_map = {}
    for item in states:
        state = State.from_dict(item["state"])
        require(state.id == item["state_id"] and state.id not in state_map and
                state.question == questions[state.problem_id][0], "Corrupt or mismatched policy checkpoint")
        require(state.prefix_seed == 42 and state.remaining == c["settings"]["remaining_tokens"],
                "Unexpected policy checkpoint seed or budget")
        allowed = eligible(state, c["settings"]["step_tokens"], c["run_config"]["answer_budget"], c["settings"]["actions"])
        require(item["eligible"] == allowed, "Inconsistent action eligibility")
        require(item["policies"].keys() == c["frozen_models"].keys(), "Frozen choices missing")
        for key in ("prefix_s", "prefix_wall_s"):
            check_metrics(item["state"][key], key)
        check_metrics(item["eligibility_s"], "eligibility_s")
        for model in item["policies"].values():
            require(model["action"] in allowed, "Ineligible frozen choice")
            check_metrics(model["controller_s"], "controller_s")
        state_map[state.id] = state
    seen = set()
    for row in outcomes:
        check_cost(row, ("continuation", "answer"))
        key = row["state_id"], row["action"], row["repeat"]
        require(key not in seen and key[0] in state_map, "Unknown or duplicate action repeat")
        state = state_map[key[0]]
        require(row["problem_id"] == state.problem_id and
                row["seed"] == derived_seed(state.prefix_seed, state.id, f"rollout:{row['repeat']}"),
                "Paired rollout identity or seed mismatch")
        seen.add(key)
    expected_keys = {(item["state_id"], a, r) for item in states for a in item["eligible"]
                     for r in range(c["settings"]["repeats"])}
    require(seen == expected_keys, "Missing or unexpected action repeat")
    timed_work = sum(r["cost"]["solver_s"] for r in outcomes)
    timed_work += sum(item["state"]["prefix_wall_s"] + item["eligibility_s"] +
                      sum(policy["controller_s"] for policy in item["policies"].values()) for item in states)
    require(timed_work <= c["comparison_wall_s"] + .001, "Policy times exceed measured serial run duration")
    return b, c


def merge(ids, baselines, comparisons, output):
    require(len(baselines) == len(comparisons) > 0 and len(ids) % len(baselines) == 0, "Missing input shards")
    width = len(ids) // len(baselines)
    require(not output.exists(), "Choose a new merge directory")
    source_protocols = {}
    inputs = {"baseline": [], "comparison": []}
    by_kind = {"baseline": baselines, "comparison": comparisons}
    files = {"baseline": ["records.jsonl"], "comparison": ["states.jsonl", "rollouts.jsonl", "errors.jsonl"]}
    manifests = {"baseline": [], "comparison": []}

    for i, (base, comp) in enumerate(zip(baselines, comparisons)):
        start, stop = i * width, (i + 1) * width
        expected = ids[start:stop]
        pair = inspect_pair(base, comp, expected)
        for kind, folder, manifest in zip(by_kind, (base, comp), pair):
            protocol = signature(manifest, kind)
            require(source_protocols.setdefault(kind, protocol) == protocol, f"Incompatible {kind} shard protocol")
            manifests[kind].append(manifest)
            names = ["manifest.json", *files[kind], "summary.json"]
            if start:
                selection = read(folder, "selection.json")
                require(selection["ids"] == expected and (selection["start"], selection["stop"]) == (start, stop)
                        and selection["method"] == kind and selection["ordered_ids_sha256"] == IDS_SHA256 and
                        selection["dataset_revision"] == manifest["dataset"]["resolved_revision"] and
                        selection["selection_seed"] == manifest["dataset"]["selection_seed"], "Invalid shard selection seal")
                names.append("selection.json")
            inputs[kind].append(dict(start=start, stop=stop, directory=folder.name,
                                     sha256={name: digest(folder / name) for name in names}))

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "merged"
        staging.mkdir()
        for kind, folders in by_kind.items():
            dest = staging / kind
            dest.mkdir()
            for name in files[kind]:
                with (dest / name).open("wb") as out:
                    for shard in folders:
                        with (shard / name).open("rb") as original:
                            shutil.copyfileobj(original, out)
            series = manifests[kind]
            m = copy.deepcopy(series[0])
            m["dataset"]["ids"] = ids
            m["aggregation"] = dict(kind="disjoint_question_shards", ordered_ids_sha256=IDS_SHA256,
                                    shard_count=len(series), inputs=inputs[kind],
                                    timing="Wall-time fields sum measured shard durations. Per-question times come from original runs.")
            if kind == "baseline":
                m["config"]["data"]["limit"] = len(ids)
                m["config_sha256"] = hashlib.sha256(json.dumps(m["config"], sort_keys=True).encode()).hexdigest()
                for key in ("run_wall_s", "setup_s", "attempts_written", "expected_attempts"):
                    m[key] = sum(s[key] for s in series)
                m["started_at"] = min(s["started_at"] for s in series)
                write_json(dest / "manifest.json", m)
                write_json(dest / "config.json", m["config"])
                rows = read_jsonl(dest / "records.jsonl")
                summary = summarize_baseline(rows, load_config(dest / "config.json"), len(ids))
                require(all(r["score_ready_for_reporting"] for r in summary), "Baseline summary incomplete")
                write_json(dest / "summary.json", summary)
                with (dest / "summary.csv").open("w", newline="") as out:
                    writer = csv.DictWriter(out, fieldnames=list(summary[0]))
                    writer.writeheader()
                    writer.writerows(summary)
            else:
                m["run_config"]["data"]["limit"] = len(ids)
                if any(s.get("git_commit") != m.get("git_commit") for s in series):
                    m["git_commit"] = None
                m["settings"]["run_config"] = "config.json"
                m["comparison_wall_s"] = sum(s["comparison_wall_s"] for s in series)
                m["counts"] = {k: sum(s["counts"][k] for s in series) for k in m["counts"]}
                write_json(dest / "config.json", m["run_config"])
                write_json(dest / "settings.json", m["settings"])
                write_json(dest / "manifest.json", m)
                summary = summarize_comparison(dest)
                require(summary["score_ready_for_reporting"], "Incomplete merged comparison")
        write_json(staging / "sources.json", inputs)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--baseline-shards", required=True, type=Path, nargs=5)
    parser.add_argument("--comparison-shards", required=True, type=Path, nargs=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ids = ordered_ids(args.ids)
    # The first native CoT run predates the 50-question extension.
    require(digest(args.baseline_shards[0] / "records.jsonl") ==
            "930f859bb6197c8f43296451c01b0a7cd0b7960425948616a56c6df807b6fc6d", "Original pilot records differ")
    merge(ids, args.baseline_shards, args.comparison_shards, args.output)


if __name__ == "__main__":
    main()
