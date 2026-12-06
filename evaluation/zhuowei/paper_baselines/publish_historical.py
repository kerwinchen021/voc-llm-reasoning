"""Audit and publish the complete nine-policy MATH-500 and pinned four-seed RTX 4090 comparisons."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys

from run_historical import ARCHIVED, SAMPLE, VOTE_SEEDS, key, read_archive
import update_leaderboard as board
from evaluation.zhuowei.grading import extract_answer
from evaluation.zhuowei.select_math500 import REVISION

STUDY = board.ROOT / "results/v68-historical-baselines"
GOLD = board.ROOT / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots" / REVISION / "test.jsonl"
COHORT = "math500-historical-nine50"
HALT, CONV, NOTHINK, SC, ESC = ("halt_entropy002", "answer_convergence_k10", "no_thinking", "sc_native4", "esc_native_w2")
METHODS = dict(board.METHODS)
METHODS.update({
    HALT: ("HALT-CoT · θ = 0.02", "External method", "Team adaptation on open-ended answers. Stop at a paragraph checkpoint if the probe produces an answer and the entropy of its first answer token is below 0.02 nats. The team chose this threshold on its development split."),
    CONV: ("Answer convergence · k = 10", "External method", "Stop on ten consecutive identical nonempty answers from greedy paragraph probes."),
    NOTHINK: ("NoThinking · one sample", "External method", "Prefill the close-thinking cue and sample one answer of up to 512 tokens. The prompted cue is charged as input."),
    SC: ("Self-consistency · four samples", "External method", "Vote over four native samples in fixed seed order. Each sample has separate thinking and answer stages capped at 1,024 and 512 tokens."),
    ESC: ("Early-stopping self-consistency · w = 2", "External method", "Test disjoint two-sample windows. Stop after two if both answers agree and are nonempty. Otherwise use four. Vote across every consumed sample."),
})
SOURCE = dict(board.PAPERS)
SOURCE.update({
    HALT: "https://openreview.net/forum?id=CX5c7C1CZa",
    CONV: "https://aclanthology.org/2025.emnlp-main.904/",
    NOTHINK: "https://arxiv.org/abs/2504.09858",
    SC: "https://arxiv.org/abs/2203.11171",
    ESC: "https://arxiv.org/abs/2401.10480",
})
TEAM_DIR = ("https://github.com/kerwinchen021/voc-llm-reasoning/blob/"
            "c80920308ffbae6075c45530bca4c86f3504eb36/runs/2026-11-21-mmlupro-485-m5-pro/ext-baselines-a/")
TEAM_RAW = TEAM_DIR + "analysis/EXT_A_SCORES.json"
TEAM_REPORT = TEAM_DIR + "analysis/EXT_A_RESULTS.md"
# final[*].all from the pinned JSON above (blob a81b7df3cdf071481eac54fcd18b9fee305b927e).
# Fields: local family, team config, accuracy %, generated tokens, delta pp, saved fraction, paired 95% CI.
TEAM_ROWS = [
    (HALT, "halt_entropy[tuned_no_saving], theta=0.02", 45.27272727272727, 841.2709090909091, 4.977272727272725, -0.14084870376734226, [2.977272727272727, 6.909090909090909]),
    (CONV, "es_conv[paper_default], k=10", 44.5, 861.4229545454546, 4.204545454545455, -0.1681769219270819, [2.25, 6.204545454545454]),
    (NOTHINK, "nothinking[only]", 30.863636363636367, 193.7659090909091, -9.43181818181818, 0.7372337687754558, [-11.272727272727273, -7.659090909090909]),
    (SC, "native_sc4[only]", 53.18181818181819, 4838.260909090909, 12.88636363636364, -5.56117265791262, [10.477272727272727, 15.045454545454545]),
    (ESC, "esc_w2[only]", 53.18181818181819, 3921.4236363636364, 12.88636363636364, -4.31784829847793, [10.477272727272727, 15.045454545454545]),
]
NOTE = ("The 50 previously evaluated questions have two paired outer seeds each. The four older policies reuse their "
        "archived measurements. HALT and answer convergence share a synchronized generation clock and charge every "
        "probe they consume, including the joint observer time. SC and ESC sum measured sequential times and tokens of "
        "their consumed samples and exclude vote replay time. These are full-configuration comparisons with different "
        "budgets. Each paired 95% interval uses frozen v68 as its comparator.")
BOX = re.compile(r"\\boxed\s*\{")
require = board.require


def records(path):
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            k = key(row)
            require(k not in rows, f"Repeated record {k} in {path.name}")
            rows[k] = row
    return rows


def boxed(value):
    return "" if value is None else "\\boxed{" + value + "}"


def audit_sample(r, direct):
    a = r["paper_audit"]
    require(a["sample_seed"] == r["seed"] and a["nothinking"] is direct, "Sample identity mismatch")
    require(a["thinking_cap"] == (0 if direct else 1024) and a["answer_cap"] == 512, "Unexpected sampling limits")
    require((r["think_tokens"] == 0 if direct else 1 <= r["think_tokens"] <= 1024)
            and 1 <= r["answer_tokens"] <= 512 and r["exit_tokens"] == 0, "Invalid sample token counts")
    pred = extract_answer(r["text"]) if BOX.search(r["text"]) else None
    require(r["final_answer"] == boxed(pred), "Sample prediction differs from generated text")
    require(sum(a["prefill_input_lengths"]) == r["input_tokens"]
            and math.isclose(a["answer_seconds"] + a["thinking_and_setup_seconds"], r["wall_seconds"]),
            "Sample input or synchronized time disagrees with component accounting")


def audit_vote(r, samples):
    a = r["paper_audit"]
    answers = [extract_answer(sample["final_answer"]) for sample in samples]
    pairs = [start for start in (0, 2) if answers[start] and answers[start] == answers[start+1]]
    is_esc = r["method"] == ESC
    n = pairs[0] + 2 if is_esc and pairs else 4
    expected = samples[:n]
    votes = Counter(v for v in answers[:n] if v is not None)
    predicted = votes.most_common(1)[0][0] if votes else None
    require(r["final_answer"] == boxed(predicted) and r["action"] == "vote" and r["stop_at"] == n,
            "Vote winner or stopping point differs from native samples")
    require(a["sample_count"] == n and a["sample_answers"] == answers[:n] and a["vote_counts"] == votes
            and a["unanimous_window"] == bool(is_esc and pairs)
            and a["sample_seeds"] == [s["seed"] for s in expected]
            and a["sample_generated_tokens"] == [s["generated_tokens"] for s in expected]
            and a["sample_wall_seconds"] == [s["wall_seconds"] for s in expected], "Vote component metadata differs")
    for field in ("generated_tokens", "input_tokens", "think_tokens", "answer_tokens", "exit_tokens", "wall_seconds", "controller_seconds"):
        require(math.isclose(r[field], sum(s[field] for s in expected)), f"Incorrect {field} charged for {key(r)}")


def audit_paragraph(r):
    a = r["paper_audit"]
    p = a["probes"]
    require(p and a["thinking_cap"] == 1024 and a["readout_cap"] == 24 and a["actual_native_tokens"] == r["think_tokens"]
            and a["timing_includes_joint_observer"] and a["timing_kind"] == "shared_online_prefix",
            "Invalid paragraph-probe configuration")
    require(a["probe_count"] == len(p) and a["generated_probe_tokens"] == sum(x["tokens"] for x in p)
            and a["generated_probe_tokens"] + r["think_tokens"] == r["generated_tokens"]
            and r["exit_tokens"] == p[-1]["tokens"] and r["stop_at"] == p[-1]["depth"]
            and r["final_answer"] == boxed(p[-1]["answer"]), "Paragraph readout or probe charges differ")
    depths = [probe["depth"] for probe in p]
    require(depths == sorted(set(depths)) and all(1 <= probe["tokens"] <= 24 and math.isfinite(probe["first_token_entropy"])
                                                 for probe in p), "Invalid paragraph probe sequence")
    seen = []
    qualified = []
    for i, probe in enumerate(p if r["action"] == "stop" else p[:-1]):
        seen.append(probe["answer"])
        consistent = len(seen) >= 10 and len(set(seen[-10:])) == 1
        meets = probe["first_token_entropy"] < .02 if r["method"] == HALT else consistent
        if probe["answer"] and meets:
            qualified.append(i)
    require(r["action"] in ("stop", "natural_end", "cap")
            and qualified == ([len(p)-1] if r["action"] == "stop" else []), "Paragraph stop disagrees with pinned rule")


def audit(study):
    ids = (study / "ids.txt").read_text().splitlines()
    expected = (board.ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines()
    require(len(ids) == 50 and ids == expected, "Expected ordered frozen 50-question cohort")
    runs = records(study / "runs.jsonl")
    measured = records(study / "measured.jsonl")
    pairs = [(qid, outer) for qid in ids for outer in VOTE_SEEDS]
    bank = {(q, seed, SAMPLE) for q, outer in pairs for seed in VOTE_SEEDS[outer]}
    require(len(bank) == 400 and runs.keys() == {(q,s,m) for q,s in pairs for m in METHODS},
            "Nine complete paired methods are required")
    new = {(q,s,m) for q,s in pairs for m in METHODS.keys() - ARCHIVED}
    require(measured.keys() == new | bank and all(measured[k] == runs[k] for k in new),
            "Combined results differ from measured outputs or sample bank is incomplete")
    archived = {key(r):r for r in read_archive("holdout")}
    require(archived.keys() == runs.keys()-new and all(r == runs[k] for k,r in archived.items()), "Archived results changed")
    env = next(iter(archived.values()))["env"]
    for r in measured.values():
        require(r["model_revision"] == "local:816d2349460f" and r["device"] == "mps/float16" and r["env"] == env,
                "Hardware, model or runtime differs from the archive")
        require(r["generated_tokens"] == r["think_tokens"] + r["answer_tokens"] + r["exit_tokens"]
                and r["input_tokens"] > 0 and r["generated_tokens"] > 0 and math.isfinite(r["wall_seconds"])
                and 0 < r["wall_seconds"] and 0 <= r["controller_seconds"] <= r["wall_seconds"], "Invalid resource accounting")
        if r["method"] in (SAMPLE, NOTHINK):
            audit_sample(r, r["method"] == NOTHINK)
        elif r["method"] in (CONV, HALT):
            audit_paragraph(r)
    for q, s in pairs:
        samples = [measured[(q, seed, SAMPLE)] for seed in VOTE_SEEDS[s]]
        for m in (SC, ESC):
            audit_vote(runs[q,s,m], samples)
        a, b = (runs[q,s,m]["paper_audit"] for m in (HALT, CONV))
        n = min(a["probe_count"], b["probe_count"])
        require(a["prompt_sha"] == b["prompt_sha"] and a["probes"][:n] == b["probes"][:n], "Shared paragraph trace mismatch")
    return {"coverage_valid": True, "questions": len(ids), "outer_seeds": list(VOTE_SEEDS), "paired_solves": len(pairs),
            "attempts": len(runs), "new_rows": len(new), "archived_rows": len(archived), "native_voting_samples": len(bank),
            "counts_by_method": dict(Counter(k[2] for k in runs)), "runs_sha256": sha256((study / "runs.jsonl").read_bytes()).hexdigest(),
            "measured_sha256": sha256((study / "measured.jsonl").read_bytes()).hexdigest(), "errors": []}


def extend_team(group):
    ids = {row[0] for row in TEAM_ROWS}
    result = [r for r in group["rows"] if r["id"] not in ids]
    for m, config, acc, tokens, delta, saved, ci in TEAM_ROWS:
        require(math.isclose(acc - 40.29545454545455, delta, abs_tol=1e-9)
                and math.isclose(1 - tokens / 737.4079545454546, saved), "Invalid pinned 4090 evidence")
        name, category, _ = METHODS[m]
        detail = ("Four-seed comparison against Original70 on 477 MMLU-Pro and 623 TabMWP development questions. "
                  f"Pinned EXT_A_SCORES.json, family/config {config}.")
        if m in (SC, ESC):
            detail += " One vote per question across four ordered seeds; its outcome and summed cost appear in all four paired slots."
        if m == HALT:
            detail += " The development sweep chose this threshold after no configuration met the token-saving target."
        result.append(dict(id=m, name=name, category=category, accuracy=acc, tokens=tokens, deltaPP=delta,
                           savingPct=100*saved, interval=f"accuracy difference versus four-seed Original70: [{ci[0]:+.2f}, {ci[1]:+.2f}] pp",
                           seconds=None, correct=None, total=None, details=detail, source=TEAM_RAW))
    return dict(group, rows=result)


def render(study, html_path):
    totals, comps, raw, scored = board.load_results(study, METHODS)
    rows, methods_text, contrasts, probe_rows = [], [], [], []
    scores = ["| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Seconds / solve | Missing final answers | Invalid grades (incl. missing) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m,(name, category, desc) in METHODS.items():
        t, s, rs = totals[m], scored[m], list(raw[m].values())
        correct = sum(int(r["correct"]) for r in s.values())
        missing = sum(not r["final_answer"].strip() for r in rs)
        invalid = sum(r["grade_status"] == "invalid_answer" for r in s.values())
        require(all(not int(r["correct"]) for r in s.values() if r["grade_status"] == "invalid_answer" or not r["final_answer"].strip()),
                "Missing or invalid answer scored as correct")
        details = [desc, f'{t["total_tokens"]:,.2f} input and generated tokens per solve. Missing final answers: {missing}/{len(s)}. '
                         f'Invalid grades including missing answers: {invalid}/{len(s)}.']
        r = dict(id=m, name=name, category=category, accuracy=100*t["accuracy"], seconds=t["wall_seconds"], tokens=t["generated_tokens"],
                 correct=correct, total=len(s))
        if m in SOURCE:
            r["source"] = SOURCE[m]
        if m in {HALT, CONV, "deer_lam095", "dynasor_i64_k3"}:
            n = mean(row["paper_audit"]["probe_count"] for row in rs)
            cost = mean(row["paper_audit"]["generated_probe_tokens"] for row in rs)
            early = sum(row["action"] == "stop" for row in rs)
            trace = f"Mean {n:.2f} probes and {cost:.2f} generated probe tokens per solve. {early}/{len(s)} policy-triggered stops."
            probe_rows.append(f"| {name} | {n:.2f} | {cost:.2f} | {early}/{len(s)} |")
            details.append(trace)
        if m in {HALT,CONV}:
            details.append("Time from shared native start to this method’s decision includes the joint observer and all consumed probes.")
        if m in {SC,ESC}:
            counts = Counter(v["paper_audit"]["sample_count"] for v in rs)
            details.append(f"{counts[2]} decisions used two samples and {counts[4]} used four. Times are sums of sequentially measured component times, excluding vote replay.")
        if m in comps:
            diff = comps[m]
            base = totals[board.REFERENCE]
            expected = {
                "accuracy_delta_pp": 100 * (t["accuracy"] - base["accuracy"]),
                "generated_token_savings_pct": 100 * (1 - t["generated_tokens"] / base["generated_tokens"]),
                "total_token_savings_pct": 100 * (1 - t["total_tokens"] / base["total_tokens"]),
                "wall_time_savings_pct": 100 * (1 - t["wall_seconds"] / base["wall_seconds"]),
            }
            require(all(math.isclose(diff["point"][k], v, abs_tol=1e-9) for k,v in expected.items()),
                    f"Paired point estimates disagree with the measured aggregates for {m}")
            estimates = [board.estimate(diff, k) for k in board.PAIRED]
            contrasts.append("| " + " | ".join([name, *estimates]) + " |")
            r["interval"] = ("paired versus frozen v68 token-first (fixed comparator). "
                             + " · ".join(f"{label} {v}" for label,v in zip(board.PAIRED.values(),estimates)))
        r["details"] = " ".join(details)
        rows.append(r)
        scores.append(f'| {name} | {correct}/{len(s)} | {r["accuracy"]:.1f}% | {r["tokens"]:,.2f} | {t["total_tokens"]:,.2f} | {r["seconds"]:.3f} | {missing} | {invalid} |')
        citation = f" [Method source]({SOURCE[m]})" if m in SOURCE else ""
        methods_text.append(f"- **{name}.** {desc}{citation}")
        if m in {SC,ESC}:
            methods_text[-1] += f" {details[-1]}"
    scope = ("50 previously evaluated MATH-500 questions · outer seeds 103303 and 103307 · 100 matched attempts per method. "
             "SC and ESC use two disjoint four-sample pools per question.")
    sampling = ("The new paragraph policies share a 1,024-token native trace and up to 24 greedy tokens per probe. "
                "The five added methods sample applicable native and full-answer stages with temperature 0.6, top-p 0.95 and top-k 20. "
                "Local full answers end at a completed nonempty free-response box, EOS or the 512-token cap. "
                "The two local voting pools use seeds (103303, 103311, 103313, 103317) and (103307, 103319, 103321, 103323). "
                "Ties use the first observed prediction. Missing extractions do not vote and count as misses when every consumed sample is missing.")
    text = "\n".join(["# Nine paired methods on MATH-500", "", scope, "", "Frozen Qwen3-0.6B · Apple M5 · MPS FP16. "+ NOTE, "",
                      *scores, "", "## Paired estimates against frozen v68 token-first", "",
                      "The difference in accuracy is candidate minus v68, in percentage points. Positive cost savings indicate a cheaper candidate. "
                      "Brackets give a 95% paired percentile interval from 2,000 question bootstraps with both seeds kept together.", "",
                      "| Method | " + " | ".join(board.PAIRED.values()) + " |", "| --- | ---: | ---: | ---: | ---: |", *contrasts, "",
                      "## Probe accounting", "", "| Method | Probes / solve | Generated probe tokens / solve | Triggered stops |",
                      "| --- | ---: | ---: | ---: |", *probe_rows, "", "## Methods and sampling", "", sampling, "", *methods_text, "",
                      f"[Protocol](PROTOCOL.md) · [Paired attempts](report/per_attempt.csv) · [Scorer summary](report/summary.json) · [Integrity audit](audit.json) · [Separate RTX 4090 evidence]({TEAM_REPORT})", ""])
    group = dict(id=COHORT, label="MATH-500 · nine paired methods", shortLabel="MATH-500 · historical paper methods (50 questions)",
                 scope=scope, hardware="Qwen3-0.6B · Apple M5 · MPS FP16", reference=board.REFERENCE, rows=rows,
                 note=NOTE+" "+sampling, source=os.path.relpath(study/"RESULTS.md",html_path.parent), sourceLabel="Open nine-method report in the project folder")
    def merge(old):
        require(any(c["id"] == "team-4090" for c in old), "Expected existing RTX 4090 cohort")
        return [group] + [extend_team(c) if c["id"] == "team-4090" else c for c in old if c["id"] != COHORT]
    return text, board.render_board(html_path, merge)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=STUDY)
    parser.add_argument("--leaderboard", type=Path, default=board.BOARD)
    parser.add_argument("--grade", action="store_true", help="Run the pinned Math-Verify scorer before publishing.")
    parser.add_argument("--dataset-jsonl", type=Path, default=GOLD, help="Pinned MATH-500 data for --grade")
    args = parser.parse_args()
    study, html = args.study_dir.resolve(), args.leaderboard.resolve()
    checks = audit(study)
    if args.grade:
        subprocess.run([sys.executable, str(board.ROOT/"evaluation/zhuowei/score_runs.py"), "--dataset-jsonl", str(args.dataset_jsonl),
                        "--selected-ids", str(study/"ids.txt"), "--runs", str(study/"runs.jsonl"), "--baseline", board.REFERENCE,
                        "--out-dir", str(study/"report")], check=True)
    report, output = render(study, html)
    board.replace_text(study/"audit.json", json.dumps(checks, indent=2)+"\n")
    board.replace_text(study/"RESULTS.md", report)
    board.replace_text(html, output)
    marker = {"runs_sha256": checks["runs_sha256"], "leaderboard_sha256": sha256(output.encode()).hexdigest(),
              "results_sha256": sha256(report.encode()).hexdigest(), "methods":len(METHODS), "attempts":checks["attempts"]}
    board.replace_text(study/"PUBLISHED.json", json.dumps(marker, indent=2)+"\n")
    print(f"Published {checks['attempts']} attempts across {len(METHODS)} methods. {study/'PUBLISHED.json'}")


if __name__ == "__main__":
    main()
