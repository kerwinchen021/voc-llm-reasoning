"""Audit and publish a 17-method matched MATH-500 comparison. Use --grade to rescore all 1,700 attempts."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import publish_historical as previous
import run_remaining as runner
import update_leaderboard as board

STUDY = board.ROOT / "results/v68-remaining-baselines"
COHORT = "math500-all17"
NEW = ("s1_b320", "code_stop_default", "thinkbrake", "lynx", "terminator", "thought_calibration", "belt", "os_pruner")
ALL = (*previous.METHODS, *NEW)
STREAM = NEW[3:]
REF = board.REFERENCE
HARDWARE = "Qwen3-0.6B · Apple M5 · MPS FP16"
SCOPE = ("Retrospective comparison on the original 50 MATH-500 holdout questions. Seeds 103303 and 103307 give "
         "100 matched attempts per configuration. Nine policies reuse previously verified runs.")
NOTE = ("All cost and accuracy intervals compare a method with frozen v68 token-first. "
        "The new configurations use synchronized online elapsed time. Historical HALT-CoT and answer-convergence "
        "timings include their shared observer. SC and ESC sum the measured times of the samples they consume, "
        "excluding vote replay. The local MATH-500 configurations and budgets are specified for each method.")
require = board.require


def read_descriptors(study):
    settings = json.loads((study / "methods.json").read_text(encoding="utf-8"))
    require(set(settings) == set(NEW), "The eight new methods require frozen descriptors in methods.json")
    for method in NEW:
        item = settings[method]
        fields = ("name", "description", "source", "timing_kind")
        require(all(isinstance(item.get(k), str) and item[k].strip() for k in fields), f"Incomplete descriptor for {method}")
        require(isinstance(item.get("adaptation"), (str, bool)) and item["adaptation"] != "",
                f"Missing adaptation label for {method}")
        require(item["source"].startswith("https://"), f"Expected a source URL for {method}")
        require(item["timing_kind"] == "online_measured", f"{method} requires a measured online run for this comparison")
        for filename, digest in item.get("frozen_artifacts", {}).items():
            require(runner.digest(artifact_path(study, filename)) == digest, f"Frozen artifact mismatch for {method}")
    return settings


def artifact_path(study, filename):
    # Allow --study-dir to relocate the frozen study and its artifacts as a unit.
    relative = Path(filename)
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe frozen artifact path")
    prefix = Path("results/v68-remaining-baselines")
    return study/relative.relative_to(prefix) if relative.is_relative_to(prefix) else board.ROOT/relative


def stream_training(study, settings):
    holdout = set((study/"ids.txt").read_text().splitlines())
    path = study/"stream_models.json"
    digest = runner.digest(path)
    model = json.loads(path.read_text(encoding="utf-8"))
    require(model["format"] == "voc-math-local-stream-v1", "Unexpected frozen stream bundle format")
    train, cal = set(model["training_ids"]), set(model["calibration_ids"])
    require(bool(train) and len(train) == len(model["training_ids"]) and bool(cal)
            and len(cal) == len(model["calibration_ids"]) and train.isdisjoint(cal)
            and holdout.isdisjoint(train | cal), "Stream fitting, calibration and holdout questions must be disjoint")
    if "dev_manifest_sha256" in model:
        manifest_path = study/"dev/manifest.json"
        receipt = json.loads((study/"dev/FROZEN.json").read_text())
        manifest = json.loads(manifest_path.read_text())
        require(digest == receipt["model_sha256"] and runner.digest(manifest_path) == receipt["manifest_sha256"] == model["dev_manifest_sha256"]
                and set(manifest["train_ids"]) == train and set(manifest["calibration_ids"]) == cal,
                "Deployed stream model does not match the fitting manifest and freeze receipt")
    info = {}
    for method in STREAM:
        matches = [sha for filename, sha in settings[method].get("frozen_artifacts", {}).items()
                   if artifact_path(study, filename).resolve() == path.resolve()]
        require(matches == [digest], f"{method} must pin the exact stream_models.json loaded by inference")
        threshold = model["thresholds"][method]
        require(math.isfinite(threshold), f"Invalid stream threshold for {method}")
        info[method] = dict(bundle_sha256=digest, training_questions=len(train), calibration_questions=len(cal),
                            training_pairs=model["training_pairs"], calibration_pairs=model["calibration_pairs"], threshold=threshold)
    return info


def native_audit(row):
    method, a = row["method"], row["paper_audit"]
    cap = 320 if method == "s1_b320" else 1024
    p, n = a["probes"], row["think_tokens"]
    require(a["thinking_cap"] == cap and a["readout_cap"] == 24 and a["actual_native_tokens"] == n and 0 < n <= cap
            and a["timing_kind"] == "standalone_online", f"Invalid native configuration for {method}")
    require(p and len(p) == a["probe_count"] and sum(probe["tokens"] for probe in p) == a["generated_probe_tokens"]
            and n + a["generated_probe_tokens"] == row["generated_tokens"] and a["decision_prefix_tokens"] == p[-1]["depth"]
            and p[-1]["depth"] == row["stop_at"] and row["exit_tokens"] == p[-1]["tokens"]
            and row["final_answer"] == previous.boxed(p[-1]["answer"]), f"Invalid native readout or cost for {method}")
    require([x["depth"] for x in p] == sorted({x["depth"] for x in p}) and all(
        0 <= x["depth"] <= n and 1 <= x["tokens"] <= 24 and x["tokens"] == len(x["log_probs"])
        and all(math.isfinite(v) and v <= 0 for v in x["log_probs"]) for x in p), f"Invalid native probe sequence for {method}")
    action = row["action"]
    require(action in {"natural_end", "cap", "stop"}, f"Unknown native finish {action}")
    if action == "cap":
        require(n == row["stop_at"] == cap, "Budget finish disagrees with maximum native depth")
    if action == "natural_end":
        require(n == row["stop_at"] + 1, "Natural finish must exclude the final stop token from the readout prefix")
    if method == "s1_b320":
        require(len(p) == 1 and action != "stop", "s1 budget variant requires a single final readout")
        return
    rejected_depths = []
    accepted = []
    for i, probe in enumerate(p):
        if "mean_probability" not in probe:
            require(i == len(p) - 1 and action != "stop", "Only the compulsory final readout can omit the CoDE-Stop gate")
            continue
        confidence = sum(math.exp(v) for v in probe["log_probs"]) / probe["tokens"]
        threshold = .95 if i == 0 else .9
        if confidence < .55:
            rejected_depths.append(probe["depth"])
        degeneration = sum(math.log(probe["depth"] / depth) + 1 for depth in rejected_depths)
        confident = probe["answer"] is not None and confidence >= threshold
        degenerate = degeneration >= 9.5
        require(math.isclose(probe["mean_probability"], confidence) and probe["confidence_threshold"] == threshold
                and math.isclose(probe["degeneration_score"], degeneration) and confident == probe["confidence_gate"]
                and degenerate == probe["degeneration_gate"], "CoDE-Stop metadata disagrees with its confidence/degeneration rule")
        if confident or degenerate:
            accepted.append(i)
    require(accepted == ([len(p) - 1] if action == "stop" else []), "CoDE-Stop decision differs from the frozen rule")


def audit_thinkbrake(row):
    a = row["paper_audit"]
    checks = a["checks"]
    require(a["tau"] == .1 and a["thinking_cap"] == a["answer_cap"] == 512 and a["timing_kind"] == "standalone_online"
            and a["actual_native_tokens"] == row["think_tokens"] and 1 <= row["think_tokens"] <= 512
            and 1 <= row["answer_tokens"] <= 512 and row["exit_tokens"] == a["generated_probe_tokens"] == a["probe_count"] == 0,
            "ThinkBrake phase budgets or token accounting differ")
    depths = [v["depth"] for v in checks]
    require(a["boundary_checks"] == len(checks) and depths == sorted(set(depths)) and all(
        0 < v["depth"] < 512 and math.isfinite(v["margin"]) and v["force_close"] == (v["margin"] <= .1) for v in checks),
        "Invalid ThinkBrake boundary decisions")
    fired = [v["depth"] for v in checks if v["force_close"]]
    require(fired == ([row["stop_at"]] if a["gate_fired"] else []) and (row["action"] == "stop") == a["gate_fired"]
            and a["gate_fired"] == row["forced_exit"] and a["decision_prefix_tokens"] == row["stop_at"]
            and row["stop_at"] == row["think_tokens"] - int(a["native_exit_marker"]),
            "ThinkBrake gate or emitted close accounting differs")
    pred = previous.extract_answer(row["text"]) if previous.BOX.search(row["text"]) else None
    require(row["final_answer"] == previous.boxed(pred) and (a["answer_finish"] == "box") == (pred is not None)
            and sum(a["prefill_input_lengths"]) == row["input_tokens"]
            and math.isclose(a["thinking_and_setup_seconds"] + a["answer_seconds"], row["wall_seconds"]),
            "ThinkBrake answer, inputs or synchronized phase times differ")


def audit_stream(row, threshold):
    a, method, action = row["paper_audit"], row["method"], row["action"]
    depth = row["stop_at"]
    stopped = action == "stop"
    require(action in {"stop", "cap", "natural_end"} and a["timing_kind"] == "standalone_online"
            and a["thinking_cap"] == 64 and a["answer_cap"] == 512 and a["exit_cap"] == 16
            and 1 <= row["think_tokens"] <= 64 and depth == a["answer_tokens_before_readout"] == row["answer_tokens"]
            and 0 <= depth <= 512 and (depth == 512) == (action == "cap") and a["threshold"] == threshold,
            f"Invalid stream finish or budget for {method}")
    checks = a["checks"]
    inspected = depth + int(stopped)
    depths = [check["depth"] for check in checks]
    require(depths == sorted(set(depths)) and all(type(check["depth"]) is int and 0 <= check["depth"] < inspected
            and type(check["newline"]) is bool and (check["depth"] > 0 or not check["newline"])
            and math.isfinite(check["score"]) for check in checks), f"Invalid stream decision positions for {method}")
    if method in ("lynx", "os_pruner"):
        require(all(check["newline"] for check in checks), f"{method} evaluated outside a newline boundary")
    else:
        step = 16 if method == "belt" else 1
        require(depths == list(range(0, inspected, step)), f"Incomplete stream checkpoints for {method}")
    hits = [c["depth"] for c in checks if c["score"] >= threshold]
    require(hits == ([depth] if stopped else []), f"{method} must stop on the first recorded threshold crossing")
    lengths, answer = a["prefill_input_lengths"], a["exit_prediction"]
    force = row["forced_exit"]
    require(type(force) is bool and (not stopped or force) and len(lengths) == (3 if force else 2)
            and all(type(v) is int and v > 0 for v in lengths) and sum(lengths) == row["input_tokens"]
            and lengths[1] >= lengths[0] + row["think_tokens"] and row["final_answer"] == previous.boxed(answer),
            f"Invalid stream readout, prefill or reported answer for {method}")
    if force:
        require(a["readout"] == "fresh_prefix_and_cached_nudge" and a["branch_prefill_tokens"] == lengths[2]
                and lengths[2] > lengths[1] + depth and 0 <= row["exit_tokens"] <= a["exit_cap"],
                f"Incorrect forced-readout accounting for {method}")
    else:
        require(a["readout"] == "last_box" and answer and "\\boxed{" in row["text"]
                and a["branch_prefill_tokens"] == row["exit_tokens"] == 0, f"Incorrect direct readout for {method}")


def check_newline_coverage(runs, ids):
    # TERMINATOR and Thought Calibration log every visited position. Their newline flags
    # can check the sparse policies wherever both decoded the same greedy prefix.
    comparisons = 0
    for q in ids:
        for seed in board.SEEDS:
            for sparse in ("lynx", "os_pruner"):
                s = runs[q,seed,sparse]
                sparse_checks = s["paper_audit"]["checks"]
                sparse_span = s["stop_at"] + int(s["action"] == "stop")
                for dense in ("terminator", "thought_calibration"):
                    d = runs[q,seed,dense]
                    if d["think_sha"] != s["think_sha"] or not (s["text"].startswith(d["text"]) or d["text"].startswith(s["text"])):
                        continue
                    common = min(sparse_span, d["stop_at"] + int(d["action"] == "stop"))
                    expected = [c["depth"] for c in d["paper_audit"]["checks"] if c["depth"] < common and c["newline"]]
                    require([c["depth"] for c in sparse_checks if c["depth"] < common] == expected,
                            f"Missing or extra newline check for {sparse} on shared prefix {q} {seed}")
                    comparisons += 1
    return comparisons


def audit(study, settings):
    ids = (study / "ids.txt").read_text().splitlines()
    require(ids == (previous.STUDY / "ids.txt").read_text().splitlines() and len(set(ids)) == 50,
            "Expected the original ordered 50 held-out questions")
    archive_bytes = (previous.STUDY / "runs.jsonl").read_bytes()
    marker = json.loads((previous.STUDY / "PUBLISHED.json").read_text())
    archive_hash = sha256(archive_bytes).hexdigest()
    require(marker["attempts"] == 900 and marker["methods"] == 9 and marker["runs_sha256"] == archive_hash,
            "Nine-method archive differs from its published digest")
    archived = previous.records(previous.STUDY / "runs.jsonl")
    runs = previous.records(study / "runs.jsonl")
    expected = {(q, s, m) for q in ids for s in board.SEEDS for m in ALL}
    require(runs.keys() == expected, f"Expected exactly 1,700 paired scores; found {len(runs)} raw attempts")
    require(len(archived) == 900 and all(runs.get(k) == r for k,r in archived.items()),
            "Previously published attempts changed in the new comparison")
    env = next(iter(archived.values()))["env"]
    config_hash = {m: runner.descriptor_hash(settings[m]) for m in NEW}
    group_hashes = {}
    for group, (_, methods) in runner.GROUPS.items():
        path = study / (group + ".jsonl")
        if path.is_file():
            batch = previous.records(path)
            require(batch.keys() == {key for key in runs if key[2] in methods}
                    and all(row == runs[key] for key,row in batch.items()), f"Combined rows differ from {path.name}")
            group_hashes[group] = runner.digest(path)
    fitted = stream_training(study, settings)
    versions = {m: set() for m in NEW}
    for k, row in runs.items():
        method = row["method"]
        if method not in settings:
            continue
        a = row["paper_audit"]
        require(a["configuration_sha256"] == config_hash[method], f"{k} differs from its frozen descriptor")
        require(row["env"] == env and row["device"] == "mps/float16" and row["model_revision"] == "local:816d2349460f",
                f"{k} uses a different inference environment")
        require(isinstance(row["policy_version"], str) and row["policy_version"].startswith(method+"|code:")
                and row["policy_version"].endswith("|cfg:"+config_hash[method]) and isinstance(row["final_answer"], str),
                f"Missing recorded policy or prediction for {k}")
        versions[method].add(row["policy_version"])
        require(all(type(row[f]) is int and row[f] >= 0 for f in ("input_tokens", "generated_tokens", "think_tokens", "answer_tokens", "exit_tokens"))
                and row["generated_tokens"] == row["think_tokens"] + row["answer_tokens"] + row["exit_tokens"]
                and row["generated_tokens"] > 0 and row["input_tokens"] > 0
                and math.isfinite(row["wall_seconds"]) and row["wall_seconds"] > 0
                and 0 <= row["controller_seconds"] <= row["wall_seconds"], f"Invalid charged cost for {k}")
        if method in NEW[:2]:
            native_audit(row)
        elif method == "thinkbrake":
            audit_thinkbrake(row)
        else:
            audit_stream(row, fitted[method]["threshold"])
    require(all(len(v) == 1 for v in versions.values()), "Multiple policy versions within a configuration")
    return dict(coverage_valid=True, questions=len(ids), seeds=list(board.SEEDS), paired_solves=len(ids)*len(board.SEEDS),
                attempts=len(runs), archived_attempts=len(archived), new_attempts=len(runs)-len(archived),
                counts_by_method=dict(Counter(k[2] for k in runs)), methods_sha256=config_hash, stream_fit=fitted,
                shared_newline_prefix_checks=check_newline_coverage(runs, ids), group_sha256=group_hashes, policy_versions={m: next(iter(v)) for m,v in versions.items()}, archived_runs_sha256=archive_hash,
                runs_sha256=sha256((study/"runs.jsonl").read_bytes()).hexdigest(), errors=[])


def method_info(settings):
    result = {m:(v[0], v[1], v[2], previous.SOURCE.get(m)) for m,v in previous.METHODS.items()}
    for m in NEW:
        d = settings[m]
        relation = d["adaptation"]
        adaptation = ("Local adaptation. " if relation is True else "") if isinstance(relation, bool) else relation.strip() + " "
        result[m] = (d["name"], "External method", adaptation + d["description"], d["source"])
    return result


def render(study, score_dir, html, settings, audit_result):
    info = method_info(settings)
    totals, comps, raw, scored = board.load_results(score_dir, info)
    summary = json.loads((score_dir/"report/summary.json").read_text())
    require(summary["dataset_revision"] == previous.REVISION, "Unexpected MATH-500 dataset revision")
    with (previous.STUDY/"report/per_attempt.csv").open(newline="", encoding="utf-8") as stream:
        for archived_grade in csv.DictReader(stream):
            m, q, s = archived_grade["method"], archived_grade["problem_id"], int(archived_grade["seed"])
            actual = scored[m][q, s]
            require(all(actual[f] == archived_grade[f] for f in ("correct", "grade_status", "prediction")),
                    f"Archived grade changed for {m}, {q}, {s}")
    rows, score_lines, diff_lines, method_lines = [], [], [], []
    ref_scores, ref = scored[REF], totals[REF]
    for m, (name, category, description, source) in info.items():
        t, s = totals[m], scored[m]
        ok = sum(int(attempt["correct"]) for attempt in s.values())
        missing = sum(not attempt["final_answer"].strip() for attempt in s.values())
        invalid = sum(attempt["grade_status"] == "invalid_answer" for attempt in s.values())
        require(all(not int(attempt["correct"]) for attempt in s.values()
                    if not attempt["final_answer"].strip() or attempt["grade_status"] == "invalid_answer"),
                f"Invalid or missing answer scored as correct for {m}")
        row = dict(id=m, name=name, category=category, accuracy=100*t["accuracy"], tokens=t["generated_tokens"],
                   seconds=t["wall_seconds"], correct=ok, total=len(s))
        fit = audit_result["stream_fit"].get(m)
        if fit:
            description += (f' The frozen head used {fit["training_questions"]} development questions for fitting and '
                            f'{fit["calibration_questions"]} separate questions for calibration. '
                            f'Its stopping threshold is {fit["threshold"]:.4g}.')
        details = [description, f'{t["total_tokens"]:,.2f} input and generated tokens per solve. '
                   f'Missing final answers: {missing}. Invalid grades including missing answers: {invalid}.']
        if m in settings:
            details.append("Synchronized online elapsed time.")
        if m in STREAM:
            gates = sum(r["action"] == "stop" for r in raw[m].values())
            checks = sum(len(r["paper_audit"]["checks"]) for r in raw[m].values())
            details.append(f"Recorded {checks / len(s):.2f} decision checks per solve and {gates}/{len(s)} threshold-triggered stops.")
        if m in (previous.HALT, previous.CONV):
            details.append("Elapsed time includes the shared paragraph observer.")
        if m in (previous.SC, previous.ESC):
            counts = Counter(r["paper_audit"]["sample_count"] for r in raw[m].values())
            details.append(f"{counts[2]} decisions used two samples and {counts[4]} used four. The sequential time sum excludes vote replay.")
        if m in comps:
            c = comps[m]
            points = (100*(t["accuracy"]-ref["accuracy"]), 100*(1-t["generated_tokens"]/ref["generated_tokens"]),
                      100*(1-t["total_tokens"]/ref["total_tokens"]), 100*(1-t["wall_seconds"]/ref["wall_seconds"]))
            require(all(math.isclose(c["point"][k], point, abs_tol=1e-9) for k,point in zip(board.PAIRED,points)),
                    f"Paired differences disagree with measurements for {m}")
            values = [board.estimate(c, k) for k in board.PAIRED]
            row["interval"] = ("paired versus frozen v68 token-first (fixed comparator). "
                               + " · ".join(f"{label} {value}" for label,value in zip(board.PAIRED.values(),values)))
            gains = sum(int(a["correct"]) > int(ref_scores[key]["correct"]) for key,a in s.items())
            losses = sum(int(a["correct"]) < int(ref_scores[key]["correct"]) for key,a in s.items())
            details.append(f"Versus v68: {gains} newly correct and {losses} newly incorrect paired attempts.")
            diff_lines.append("| " + " | ".join([name, *values, f"{gains} / {losses}"]) + " |")
        if source:
            row["source"] = source
        row["details"] = " ".join(details)
        rows.append(row)
        score_lines.append((row["accuracy"], row["tokens"], f'| {name} | {ok}/{len(s)} | {row["accuracy"]:.1f}% | {row["tokens"]:,.2f} | '
                            f'{t["total_tokens"]:,.2f} | {t["wall_seconds"]:.3f} | {missing} | {invalid} |'))
        link = f" [Source]({source})" if source else ""
        paper = settings.get(m, {}).get("paper")
        if paper and paper != source:
            link += f" [Paper]({paper})"
        method_lines.append(f"- **{name}.** {description}{link}")

    report = "\n".join(["# Seventeen paired MATH-500 configurations", "", SCOPE, "", HARDWARE + ". " + NOTE, "",
        "The comparison includes v68, Full 512, and local implementations of fifteen external method families. "
        "Each configuration below documents its relationship to its source.", "",
        "## Accuracy and inference costs", "", "Methods are sorted by observed accuracy, then by generated tokens per solve.", "",
        "| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Seconds / solve | Missing answers | Invalid grades (incl. missing) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(line for _,_,line in sorted(score_lines, key=lambda item:(-item[0],item[1]))), "",
        "## Paired differences relative to v68 token-first", "",
        "Accuracy is the candidate minus v68 in percentage points. Positive savings mean the candidate used fewer resources. "
        "Brackets are paired 95% percentile intervals from 2,000 question-level resamples with both seeds retained. "
        "Each interval describes its individual comparison. Gains and losses count discordant attempts.", "",
        "| Method | " + " | ".join(board.PAIRED.values()) + " | Gained / lost correct attempts |",
        "| --- | ---: | ---: | ---: | ---: | ---: |", *diff_lines, "", "## Configurations", "",
        *method_lines, "", "[Frozen method descriptors](methods.json) · [Scored attempts](report/per_attempt.csv) · "
        "[Paired estimates](report/summary.json) · [Integrity audit](audit.json) · "
        "[Previous nine-method results](../v68-historical-baselines/RESULTS.md)", ""])
    group = dict(id=COHORT, label="MATH-500 · 17 paired configurations", shortLabel="MATH-500 · all 17 methods (50 questions)",
                 scope=SCOPE, hardware=HARDWARE, reference=REF, rows=rows, note=NOTE, source=os.path.relpath(study/"RESULTS.md",html.parent),
                 sourceLabel="Open the complete MATH-500 report in the project folder")
    def merge(old):
        require(any(c["id"] == previous.COHORT for c in old), "Missing nine-method cohort in existing leaderboard")
        return [group, *(c for c in old if c["id"] != COHORT)]
    return report, board.render_board(html, merge)


def publish(study, html, dataset):
    settings = read_descriptors(study)
    audit_result = audit(study, settings)
    with TemporaryDirectory(prefix=".publication-", dir=study) as tmp:
        where = study
        if dataset is not None:
            where = Path(tmp)
            for name in ("ids.txt", "runs.jsonl"):
                (where/name).symlink_to(study/name)
            subprocess.run([sys.executable, str(board.ROOT/"evaluation/zhuowei/score_runs.py"), "--dataset-jsonl", str(dataset),
                            "--selected-ids", str(where/"ids.txt"), "--runs", str(where/"runs.jsonl"),
                            "--baseline", REF, "--out-dir", str(where/"report")], check=True)
        report, output = render(study, where, html, settings, audit_result)
        require(read_descriptors(study) == settings and sha256((study/"runs.jsonl").read_bytes()).hexdigest() == audit_result["runs_sha256"],
                "Inputs changed during scoring")
        if dataset is not None:
            out = study/"report"
            out.mkdir(exist_ok=True)
            for name in ("per_attempt.csv", "summary.json"):
                (where/"report"/name).replace(out/name)
    board.replace_text(study/"audit.json",json.dumps(audit_result, indent=2)+"\n")
    board.replace_text(study/"RESULTS.md",report)
    board.replace_text(html,output)
    marker = {"methods":len(ALL), "attempts":audit_result["attempts"], "runs_sha256":audit_result["runs_sha256"],
              "leaderboard_sha256":sha256(output.encode()).hexdigest(), "results_sha256":sha256(report.encode()).hexdigest(),
              "methods_file_sha256":runner.digest(study/"methods.json"), "scorer_summary_sha256":runner.digest(study/"report/summary.json"),
              "scored_attempts_sha256":runner.digest(study/"report/per_attempt.csv")}
    board.replace_text(study/"PUBLISHED.json",json.dumps(marker, indent=2)+"\n")
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=STUDY)
    parser.add_argument("--leaderboard", type=Path, default=board.BOARD)
    parser.add_argument("--grade", action="store_true", help="Run the pinned Math-Verify scorer before publishing")
    parser.add_argument("--dataset-jsonl", type=Path, default=previous.GOLD)
    args = parser.parse_args()
    result = publish(args.study_dir.resolve(), args.leaderboard.resolve(), args.dataset_jsonl if args.grade else None)
    print(f"Published {result['attempts']} MATH-500 attempts across {result['methods']} configurations.")


if __name__ == "__main__":
    main()
