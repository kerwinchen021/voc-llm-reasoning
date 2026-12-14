"""Evaluate the prespecified independent 50-question hard MATH follow-up on CPU."""

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from scripts.audit_math500_grades import DATA_SHA256, audit as regrade
from scripts.merge_math500_shards import inspect_pair, signature
from scripts.report_math500 import baseline_rows, policy_rows
from voc_controller.pipeline import read_jsonl
from voc_controller.tradeoff import _fixed, _replay, paired_comparison


FRESH_SHA = "93079f574baaef38c817ffb92c8c1ae7b9d6b4ee7e1ebf1964b3f3152d52fdd7"
ORIGINAL_SHA = "4aa05ffb293f3bb49114743560b1cab682624708d7b4487ce64512f52fe369bb"
ORIGINAL_TABLE_SHA = "ded04395d81ef2ee135141ba2fdbca9da176c07885891f93997602f9510bba86"
ORIGINAL_ARCHIVE_SHA = "76deb47791b8a9d45b6c6d450cd5b2f8f4043195170b05f3ad5cd3b3344d6c23"
VOC = "VoC_GainCost_lambda_0.1"
RESTART = "RESTART_ELSE_STOP"
NAMES = {VOC: "Frozen VoC Controller", RESTART: "Fixed RESTART (else STOP)",
         "Confidence_lambda_0.1": "Confidence early stopping", "SelfAssess_lambda_0.1": "SelfAssess",
         "STOP": "Fixed STOP", "CONTINUE_ELSE_STOP": "Fixed CONTINUE (else STOP)",
         "VERIFY_ELSE_STOP": "Fixed VERIFY (else STOP)"}
COSTS = ("mean_generated_tokens", "mean_solver_seconds", "mean_tool_calls",
         "mean_tool_seconds", "mean_controller_seconds")
RAW = {"baseline": ("manifest.json", "records.jsonl", "summary.json"),
       "comparison": ("manifest.json", "states.jsonl", "rollouts.jsonl", "errors.jsonl", "summary.json")}


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input does not match its predeclared SHA-256: {path.name}")
    return data


def membership(original_file, fresh_file, official_file):
    original = checked_bytes(original_file, ORIGINAL_SHA).decode().splitlines()
    fresh = checked_bytes(fresh_file, FRESH_SHA).decode().splitlines()
    dataset = list(map(json.loads, checked_bytes(official_file, DATA_SHA256).splitlines()))
    random.Random(42).shuffle(dataset)
    levels = {"math500:" + q["unique_id"]: q["level"] for q in dataset}
    order = list(levels)
    if (len(order) != 500 or original != order[:50] or fresh != [q for q in order[50:] if levels[q] in (4, 5)][:50]
            or Counter(levels[q] for q in fresh) != {4: 27, 5: 23}):
        raise ValueError("Sample membership or official difficulty labels differ from the frozen design")
    return original, fresh, levels


def comparable(manifest, kind):
    result = signature(copy.deepcopy(manifest), kind)
    config = result["config" if kind == "baseline" else "run_config"]
    del config["data"]["limit"]
    return result


def native_question_rows(baseline, comparison, base_manifest, comp_manifest):
    states = read_jsonl(comparison / "states.jsonl")
    outcomes = defaultdict(list)
    for row in read_jsonl(comparison / "rollouts.jsonl"):
        outcomes[row["state_id"], row["action"]].append(row)
    policies = _fixed(states, outcomes)
    for name in comp_manifest["frozen_models"]:
        def choose(item, policy=name):
            choice = item["policies"][policy]
            return choice["action"], choice["controller_s"], choice.get("overhead", {})
        policies[name] = _replay(states, outcomes, choose)
    rows = []
    for name, policy in policies.items():
        for item, result in zip(states, policy):
            seconds = result["full_solver_s"] + item["eligibility_s"] + result["controller_s_cpu"]
            rows.append(dict(problem_id=item["state"]["problem_id"], method=name, action=result["action"],
                             outcomes=2, accuracy=result["accuracy"], mean_generated_tokens=result["full_generated_tokens"],
                             mean_solver_seconds=seconds, mean_tool_calls=result["tool_calls"],
                             mean_tool_seconds=result["tool_s"], mean_controller_seconds=result["controller_s_cpu"]))
    for record in read_jsonl(baseline / "records.jsonl"):
        rows.append(dict(problem_id=record["problem_id"], method=f"CoT {record['reasoning_budget']}", action="",
                         outcomes=1, accuracy=int(record["correct"]), mean_generated_tokens=record["cost"]["generated_tokens"],
                         mean_solver_seconds=record["cost"]["solver_s"], mean_tool_calls=record["cost"]["tool_calls"],
                         mean_tool_seconds=0.0, mean_controller_seconds=record["cost"]["controller_s"]))
    expected = set(base_manifest["dataset"]["ids"])
    native = baseline_rows(baseline, base_manifest, expected) + policy_rows(comparison, comp_manifest, expected)
    for point in native:
        matches = [r for r in rows if r["method"] == point["method"]]
        if (len(matches) != len(expected) or {r["problem_id"] for r in matches} != expected
                or any(not math.isclose(mean(r[m] for r in matches), point[m], rel_tol=1e-11, abs_tol=1e-11)
                       for m in ("accuracy", *COSTS))):
            raise ValueError(f"Disagreement with native metrics for {point['method']}")
    if len(rows) != len(native) * len(expected):
        raise ValueError("Unexpected policy rows")
    return rows, sum("VERIFY" in s["eligible"] for s in states)


def contrast(rows, ids):
    """Weight each question once, pair by ID, and retain disagreements even when correctness ties."""
    pairs = defaultdict(dict)
    for r in rows:
        q, name = r["problem_id"], r["method"]
        if q in ids and name in (VOC, RESTART):
            if name in pairs[q]:
                raise ValueError(f"Repeated method/question: {name}, {q}")
            pairs[q][name] = r
    if not ids or set(pairs) != set(ids) or any(set(v) != {VOC, RESTART} for v in pairs.values()):
        raise ValueError("Missing paired question or method")
    ordered = [pairs[q] for q in sorted(ids)]
    def samples(name):
        return [dict(question_key=q[name]["problem_id"], accuracy=float(q[name]["accuracy"]),
                     full_generated_tokens=float(q[name]["mean_generated_tokens"]),
                     full_solver_s=float(q[name]["mean_solver_seconds"])) for q in ordered]
    voc, restart = samples(VOC), samples(RESTART)
    diff = paired_comparison(voc, restart, samples=20000, seed=42)
    changed = sum(q[VOC]["action"] != q[RESTART]["action"] for q in ordered)
    wins = sum(a["accuracy"] > b["accuracy"] for a, b in zip(voc, restart))
    losses = sum(a["accuracy"] < b["accuracy"] for a, b in zip(voc, restart))
    return dict(questions=len(ids), voc_accuracy=mean(r["accuracy"] for r in voc),
                restart_accuracy=mean(r["accuracy"] for r in restart), action_disagreements=changed,
                voc_action_counts=dict(Counter(q[VOC]["action"] for q in ordered)),
                higher_score=wins, lower_score=losses, same_score=len(ids) - wins - losses, paired=diff)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive(path, files):
    hashes = {}
    with path.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, source in sorted(files.items()):
                data = source.read_bytes()
                hashes[name] = hashlib.sha256(data).hexdigest()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path, mode="r:gz") as tar:
        if {m.name: hashlib.sha256(tar.extractfile(m).read()).hexdigest() for m in tar.getmembers()} != hashes:
            raise ValueError("Raw archive failed its byte-for-byte verification")
    return hashes


def write_report(directory, methods, contrasts, counts, verify_states):
    fresh = contrasts["fresh_hard50"]
    md = ["# Frozen controller on 50 additional hard MATH-500 questions", "",
          "These 50 previously unevaluated Level 4–5 test questions were selected by official difficulty before their outcomes were measured. All methods use the same frozen Qwen3-0.6B and the original evaluation settings. Each policy commits to an action before observing the two paired outcomes.", "",
          "| Method | Correct outcomes | Accuracy | Generated tokens per question | Solver seconds per question |",
          "| --- | ---: | ---: | ---: | ---: |"]
    for row in methods:
        md.append(f"| {NAMES.get(row['method'],row['method'])} | {row['correct_outcomes']}/{row['outcomes']} | {row['accuracy']:.1%} | "
                  f"{row['mean_generated_tokens']:,.2f} | {row['mean_solver_seconds']:.3f} |")
    md += ["", "## VoC versus fixed RESTART", "",
           "The new 50 hard questions supply the fresh comparison. The original 26 hard questions were inspected before the follow-up, and the pooled 76 and individual difficulty levels provide descriptive checks. Every difference below is VoC minus fixed RESTART. Negative token or time differences indicate a saving.", "",
           "| Sample | VoC accuracy | Fixed RESTART accuracy | Accuracy difference (pp) | Token difference per question | Time difference per question (s) | Actions that differed |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    labels = {"fresh_hard50": "Fresh hard 50", "original_hard26": "Original hard 26", "pooled_hard76": "Pooled hard 76",
              "fresh_level4": "Fresh Level 4", "fresh_level5": "Fresh Level 5"}
    for name, c in contrasts.items():
        dif = c["paired"]
        md.append(f"| {labels[name]} (n={c['questions']}) | {c['voc_accuracy']:.1%} | {c['restart_accuracy']:.1%} | "
                  f"{100*dif['accuracy']['mean_difference']:+.2f} | {dif['full_generated_tokens']['mean_difference']:+.2f} | "
                  f"{dif['full_solver_s']['mean_difference']:+.3f} | {c['action_disagreements']} |")
    def interval(field, scale, fmt):
        ci = fresh["paired"][field]["bootstrap_95"]
        return f"{ci['low'] * scale:+.{fmt}f} to {ci['high'] * scale:+.{fmt}f}"
    md += ["", f"On the fresh sample, the question counts by paired score were {fresh['higher_score']} higher, {fresh['lower_score']} lower, "
           f"and {fresh['same_score']} tied for VoC. The paired 95% bootstrap intervals for the mean differences were "
           f"{interval('accuracy',100,1)} percentage points for accuracy, {interval('full_generated_tokens',1,2)} generated tokens and "
           f"{interval('full_solver_s',1,3)} solver seconds per question. The bootstrap resamples whole questions "
           "(20,000 draws, seed 42) and retains all outcomes of each question together. When policies choose the same action, "
           "they share the saved outcome samples. Few score disagreements limit precision, including when an empirical interval has zero width.", "",
           f"All {sum(counts['fixed_budget'].values())} fixed-budget answers and {sum(counts['paired_actions'].values())} paired action "
           f"outcomes were regraded against the pinned official references. VERIFY was eligible on {verify_states}/50 questions. "
           "Invalid final answers count as misses. Solver seconds include the selected action, shared checkpoint and measured policy overhead. "
           "The follow-up sampled only hard questions, so a fresh hard-versus-easy effect cannot be estimated here.", "",
           "[Per-question outcomes and costs](per_question.csv) · [All method means](methods.csv) · [Paired estimates](comparison.json) · [Audit and input hashes](audit.json) · [CPU replay](REPRODUCE.md)", ""]
    (directory / "README.md").write_text("\n".join(md))


def run(original, ids_file, test_jsonl, baselines, comparisons, output):
    old, new, levels = membership(original/"selected_ids.txt", ids_file, test_jsonl)
    if len(baselines) != 5 or len(comparisons) != 5:
        raise ValueError("Expected five matched ten-question shard pairs")
    if output.exists():
        raise FileExistsError(f"Choose a fresh report directory: {output}")
    old_data = checked_bytes(original/"per_question.csv", ORIGINAL_TABLE_SHA)
    old_rows = list(csv.DictReader(io.StringIO(old_data.decode())))
    raw_old = checked_bytes(original/"inputs.tar.gz", ORIGINAL_ARCHIVE_SHA)
    with tarfile.open(fileobj=io.BytesIO(raw_old), mode="r:gz") as tar:
        protocols = {kind: comparable(json.load(tar.extractfile(f"{kind}/manifest.json")), kind) for kind in RAW}
    counts = {"fixed_budget": Counter(), "paired_actions": Counter()}
    all_rows, raw_files = [], {}
    verify_states = 0
    for i, (baseline, comparison) in enumerate(zip(baselines, comparisons)):
        expected = new[10*i:10*(i+1)]
        b, c = inspect_pair(baseline, comparison, expected)
        for kind, source, manifest in (("baseline", baseline, b), ("comparison", comparison, c)):
            if comparable(manifest, kind) != protocols[kind]:
                raise ValueError(f"{kind} inference or policy settings differ from the original evaluation")
            for name in RAW[kind]:
                raw_files[f"{kind}-{i+1}/{name}"] = source/name
            selection_path = source / "selection.json"
            seal = json.loads(selection_path.read_bytes())
            wanted = dict(mode="hard", method=kind, start=10*i, stop=10*(i+1), ids=expected,
                          previous_ids_sha256=ORIGINAL_SHA, ordered_ids_sha256=FRESH_SHA,
                          selection_seed=42, test_jsonl_sha256=DATA_SHA256,
                          dataset_revision=manifest["dataset"]["resolved_revision"])
            if any(seal.get(key) != val for key,val in wanted.items()):
                raise ValueError(f"Extension selection seal differs for {kind} shard {i+1}")
            raw_files[f"{kind}-{i+1}/selection.json"] = selection_path
        grade = regrade(baseline, comparison, test_jsonl)
        for kind, value in counts.items():
            value.update(grade["checks"][kind]["statuses"])
        rows, eligible = native_question_rows(baseline, comparison, b, c)
        all_rows.extend(rows)
        verify_states += eligible
    rank = {q: i+1 for i,q in enumerate(new)}
    all_rows.sort(key=lambda r:(rank[r["problem_id"]],r["method"]))
    formatted = [dict(position=rank[r["problem_id"]], level=levels[r["problem_id"]], **r) for r in all_rows]
    methods = []
    for method in sorted({r["method"] for r in all_rows}):
        rs = [r for r in all_rows if r["method"] == method]
        methods.append(dict(method=method, questions=len(rs), outcomes=sum(r["outcomes"] for r in rs),
                            correct_outcomes=sum(round(r["accuracy"]*r["outcomes"]) for r in rs),
                            **{metric: mean(r[metric] for r in rs) for metric in ("accuracy", *COSTS)}))
    old_hard = {q for q in old if levels[q] in (4, 5)}
    contrasts = dict(fresh_hard50=contrast(all_rows, set(new)), original_hard26=contrast(old_rows, old_hard),
                     pooled_hard76=contrast(old_rows + all_rows, old_hard | set(new)))
    for level in (4, 5):
        contrasts[f"fresh_level{level}"] = contrast(all_rows, {q for q in new if levels[q] == level})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"report"
        staged.mkdir()
        write_csv(staged/"per_question.csv", formatted)
        write_csv(staged/"methods.csv", methods)
        (staged/"comparison.json").write_text(json.dumps(contrasts, indent=2)+"\n")
        shutil.copyfile(ids_file, staged/"selected_ids.txt")
        archived = staged/"raw_inputs.tar.gz"
        hashes = archive(archived, raw_files)
        audit = {"questions":len(new), "fresh_levels":dict(Counter(levels[q] for q in new)),
                 "fresh_ids_sha256": FRESH_SHA, "original_ids_sha256": ORIGINAL_SHA,
                 "original_table_sha256": ORIGINAL_TABLE_SHA, "original_archive_sha256": ORIGINAL_ARCHIVE_SHA,
                 "official_test_jsonl_sha256": DATA_SHA256, "math_verify": grade["math_verify"],
                 "dataset_revision": grade["dataset_revision"], "grades":counts, "verify_eligible_questions":verify_states,
                 "raw_archive_sha256": hashlib.sha256(archived.read_bytes()).hexdigest(), "raw_files_sha256":hashes}
        (staged/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
        write_report(staged, methods, contrasts, counts, verify_states)
        (staged/"REPRODUCE.md").write_text(REPLAY)
        staged.rename(output)


REPLAY = """# Reproduce the hard-question follow-up on CPU

From the repository root, set `release` to the published directory containing this file and `official` to a local copy of the pinned MATH-500 `test.jsonl`. Its SHA-256 is recorded in `audit.json`. The original 50-question inputs and score table are available under `artifacts/zc-math50`. Use Python 3.11 with the project controller dependencies and Math-Verify 0.9.0 installed. Choose an unused replay directory.

```bash
work=outputs/hard50-replay
mkdir -p "$work/raw"
tar -xzf "$release/raw_inputs.tar.gz" -C "$work/raw"
python -m scripts.report_math500_hard_followup \\
  --original artifacts/zc-math50 --ids "$release/selected_ids.txt" --test-jsonl "$official" \\
  --baseline-shards "$work"/raw/baseline-* --comparison-shards "$work"/raw/comparison-* \\
  --output "$work/report"
diff -u "$release/methods.csv" "$work/report/methods.csv"
diff -u "$release/comparison.json" "$work/report/comparison.json"
```

The replay checks sample membership and model settings, regrades all generated answers, recomputes policy costs and intervals, and verifies the raw archive. It runs from saved outcomes with no model inference.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original","ids","test-jsonl","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("baseline-shards","comparison-shards"):
        parser.add_argument("--"+name,type=Path,required=True,nargs=5)
    args = parser.parse_args()
    run(args.original,args.ids,args.test_jsonl,args.baseline_shards,args.comparison_shards,args.output)
