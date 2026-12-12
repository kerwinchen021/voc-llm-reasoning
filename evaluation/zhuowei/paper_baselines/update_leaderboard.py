"""Publish scored, complete DEER and Dynasor-CoT comparisons to the local leaderboard."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/v68-paper-baselines"
BOARD = ROOT / "evaluation/zhuowei/V68_LEADERBOARD.html"
COHORT = "math500-online-paper-methods50"
REFERENCE = "voc_token_first"
METHODS = {
    REFERENCE: ("v68 · token-first", "Controller", "Frozen v68 token-first head (λ = 0.4). Up to 64 native thinking tokens and 512 answer-stage tokens. Archived measurement."),
    "no_early_exit": ("Full 512 · no early exit", "Baseline", "Same two-stage pipeline with early stopping disabled. Archived measurement."),
    "deer_lam095": ("DEER · λ = 0.95", "External method", "Local online DEER adaptation for open-ended MATH-500. Hesitation-triggered trial answers use the λ = 0.95 confidence gate. Up to 1,024 native reasoning tokens."),
    "dynasor_i64_k3": ("Dynasor-CoT · I = 64, k = 3", "External method", "Local online Dynasor-CoT adaptation for open-ended MATH-500. Probe every 64 native tokens and stop on three consecutive matching nonempty answers. Up to 1,024 native reasoning tokens."),
}
SEEDS = (103303, 103307)
PAPERS = {
    "deer_lam095": "https://github.com/iie-ycx/DEER",
    "dynasor_i64_k3": "https://proceedings.neurips.cc/paper_files/paper/2025/hash/d037fd021c9aace128b8ce25001cdb6c-Abstract-Conference.html",
}
COSTS = ("generated_tokens", "input_tokens", "total_tokens", "wall_seconds", "controller_seconds")
PAIRED = {
    "accuracy_delta_pp": "Accuracy difference (pp)",
    "generated_token_savings_pct": "Generated tokens saved (%)",
    "total_token_savings_pct": "Input + generated tokens saved (%)",
    "wall_time_savings_pct": "Wall time saved (%)",
}
POPULATION = ("Retrospective evaluation of the same 50 MATH-500 questions used in the original holdout. "
              "The two seeds, 103303 and 103307, give 100 paired attempts per method.")
COST_NOTE = ("External methods allow up to 1,024 native reasoning tokens and charge all generated trial answers, "
             "including unsuccessful probes. Both archived references allow 64 thinking tokens followed by a "
             "512-token answer stage. The comparison measures complete configurations. Wall time includes probe "
             "prefills and controller work where used. The reference runs were timed separately on the same stack.")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_results(study, methods=METHODS):
    ids = (study / "ids.txt").read_text(encoding="utf-8").splitlines()
    frozen = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines()
    require(len(ids) == len(set(ids)) == 50 and set(ids) == set(frozen), "Expected the original frozen 50-question set")
    pairs = {(qid, seed) for qid in ids for seed in SEEDS}
    summary = json.loads((study / "report/summary.json").read_text())
    hashes = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    run_bytes = (study / "runs.jsonl").read_bytes()
    require(summary["grader"] == "math" and summary["selected_ids_sha256"] == hashes
            and summary["runs_sha256"] == hashlib.sha256(run_bytes).hexdigest(),
            "Scorer provenance does not match the selected IDs, grader or combined runs")
    require(set(summary["methods"]) == methods.keys(), "Scored methods differ from the requested comparison")
    raw = {m: {} for m in methods}
    for line in run_bytes.splitlines():
        row = json.loads(line)
        method, pair = row["method"], (row["problem_id"], row["seed"])
        require(method in methods and pair in pairs and pair not in raw[method], "Unexpected or repeated raw solve")
        raw[method][pair] = row
    scored = {m: {} for m in methods}
    with (study / "report/per_attempt.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            method, pair = row["method"], (row["problem_id"], int(row["seed"]))
            require(method in methods and pair in raw[method] and pair not in scored[method], "Unexpected or repeated scored solve")
            original = raw[method][pair]
            require(row["correct"] in {"0", "1"} and row["final_answer"] == original["final_answer"]
                    and all(float(row[k]) == original[k] for k in ("input_tokens", "generated_tokens", "wall_seconds")),
                    f"Scored solve differs from combined run for {method} {pair}")
            scored[method][pair] = row
    comparisons = {c["candidate"]: c for c in summary["comparisons"]}
    require(len(comparisons) == len(summary["comparisons"]) == len(methods) - 1
            and comparisons.keys() == methods.keys() - {REFERENCE}, "Incomplete paired comparisons")
    for method, solved in scored.items():
        require(solved.keys() == raw[method].keys() == pairs, f"Incomplete question/seed coverage for {method}")
        totals = summary["methods"][method]
        require((totals["questions"], totals["attempts"]) == (len(ids), len(pairs)), "Unexpected number of scored attempts")
        for metric in ("accuracy", *COSTS):
            field = "correct" if metric == "accuracy" else metric
            require(math.isclose(totals[metric], mean(float(r[field]) for r in solved.values()),
                                 abs_tol=1e-10), f"Summary disagrees with scored {metric} for {method}")
        if method != REFERENCE:
            comp = comparisons[method]
            require(comp["baseline"] == REFERENCE and comp["paired_questions"] == len(ids), "Unexpected paired reference or sample")
            for key in PAIRED:
                ci = comp["bootstrap_95_ci"][key]
                require(math.isfinite(comp["point"][key]) and len(ci) == 2 and all(math.isfinite(n) for n in ci)
                        and ci[0] <= ci[1], f"Invalid paired interval for {method} {key}")
    return summary["methods"], comparisons, raw, scored


def estimate(comp, key):
    lo, hi = comp["bootstrap_95_ci"][key]
    return f'{comp["point"][key]:+.2f} [{lo:+.2f}, {hi:+.2f}]'


def build(study, board):
    totals, comps, raw, scored = load_results(study)
    rows = []
    lines = ["# MATH-500 online comparison with DEER and Dynasor-CoT", "", POPULATION, "",
             f"Qwen3-0.6B · Apple M5 · MPS FP16. {COST_NOTE}", "",
             "## Measured results", "",
             "| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Wall seconds / solve | Stopping-rule seconds / solve |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    probes = []
    base = scored[REFERENCE]
    for method, (name, category, desc) in METHODS.items():
        stats = totals[method]
        correct = sum(int(r["correct"]) for r in scored[method].values())
        row = dict(id=method, name=name, category=category, correct=correct, total=stats["attempts"],
                   accuracy=100 * stats["accuracy"], tokens=stats["generated_tokens"], seconds=stats["wall_seconds"])
        details = [desc, f'Each solve used {stats["total_tokens"]:,.2f} input and generated tokens combined. '
                         f'The stopping rule took {stats["controller_seconds"]:.3f} seconds per solve.']
        lines.append(f'| {name} | {correct}/{row["total"]} | {row["accuracy"]:.1f}% | {row["tokens"]:,.2f} | '
                     f'{stats["total_tokens"]:,.2f} | {row["seconds"]:.3f} | {stats["controller_seconds"]:.3f} |')
        if category == "External method":
            row["source"] = PAPERS[method]
            details.append("Stopping-rule time includes intermediate probe generation.")
            audits = [r["paper_audit"] for r in raw[method].values()]
            native = mean(a["actual_native_tokens"] for a in audits)
            generated = mean(a["generated_probe_tokens"] for a in audits)
            require(math.isclose(native + generated, row["tokens"]), f"Probe accounting disagrees with generated cost for {name}")
            stops = sum(r["action"] == "stop" for r in raw[method].values())
            count = mean(a["probe_count"] for a in audits)
            details.append(f"Per solve: {native:.2f} native tokens, {count:.2f} probes and {generated:.2f} generated probe tokens. "
                           f"Policy-triggered stops: {stops}/{row['total']}.")
            probes.append(f'| {name} | {native:.2f} | {count:.2f} | {generated:.2f} | {stops}/{row["total"]} |')
        if method in comps:
            comp = comps[method]
            wins = sum(int(r["correct"]) > int(base[p]["correct"]) for p, r in scored[method].items())
            losses = sum(int(r["correct"]) < int(base[p]["correct"]) for p, r in scored[method].items())
            details.append(f"Compared with frozen v68: {wins} newly correct attempts and {losses} newly incorrect.")
            row["interval"] = ("paired versus frozen v68 token-first (fixed comparator). "
                               + " · ".join(f"{label} {estimate(comp, key)}" for key, label in PAIRED.items()))
        row["details"] = " ".join(details)
        rows.append(row)

    lines += ["", "## Paired differences against frozen v68 token-first", "",
              "Each estimate shows the method minus v68 for accuracy, or the percentage saved relative to v68 for costs. "
              "The scorer bootstraps 50 questions 2,000 times, carrying both seeds together in every draw. "
              "Brackets give paired 95% intervals.", "",
              "| Method | " + " | ".join(PAIRED.values()) + " |", "| --- | ---: | ---: | ---: | ---: |"]
    for method, (name, _, _) in METHODS.items():
        if method in comps:
            lines.append("| " + name + " | " + " | ".join(estimate(comps[method], key) for key in PAIRED) + " |")
    lines += ["", "## Trial-answer costs", "",
              "| Method | Native tokens / solve | Probes / solve | Generated probe tokens / solve | Policy-triggered stops |",
              "| --- | ---: | ---: | ---: | ---: |", *probes, "",
              "[Protocol](PROTOCOL.md) · [Scored attempts](report/per_attempt.csv) · [Paired estimates](report/summary.json) · [Run and token audit](audit.json)", ""]
    report_path = study / "RESULTS.md"
    cohort = dict(id=COHORT, label="MATH-500 · online paper methods vs frozen v68",
                  shortLabel="MATH-500 · paper methods (50 questions)", scope=POPULATION,
                  hardware="Qwen3-0.6B · Apple M5 · MPS FP16", reference=REFERENCE, rows=rows,
                  note=COST_NOTE + " The selected method shows paired 95% intervals against frozen v68 for accuracy and costs.",
                  source=Path(os.path.relpath(report_path, board.parent)).as_posix(),
                  sourceLabel="Open experiment report in the project folder")
    html = render_board(board, lambda old: [cohort, *(entry for entry in old if entry["id"] != COHORT)])
    return report_path, "\n".join(lines), html


def render_board(board, update):
    html = board.read_text(encoding="utf-8")
    blocks = list(re.finditer(r'(<script type="application/json" id="cohorts">)(.*?)(</script>)', html, re.DOTALL))
    require(len(blocks) == 1, "Leaderboard must contain one cohort data block")
    block = blocks[0]
    old = json.loads(block.group(2))
    require(isinstance(old, list) and len({entry["id"] for entry in old}) == len(old), "Invalid existing leaderboard cohorts")
    data = update(old)
    embedded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).replace("<", "\\u003c")
    return html[:block.start(2)] + embedded + html[block.end(2):]


def replace_text(path, contents):
    with NamedTemporaryFile("w", dir=path.parent, prefix="."+path.name+".", encoding="utf-8", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(contents)
            tmp.flush()
            os.chmod(staged, path.stat().st_mode & 0o777 if path.exists() else 0o644)
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=STUDY)
    parser.add_argument("--leaderboard", type=Path, default=BOARD)
    args = parser.parse_args()
    path, report, html = build(args.study_dir.resolve(), args.leaderboard.resolve())
    replace_text(path, report)
    replace_text(args.leaderboard, html)
    print(f"{path}\n{args.leaderboard}")


if __name__ == "__main__":
    main()
