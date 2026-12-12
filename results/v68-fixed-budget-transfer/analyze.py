"""Select a fixed cap on development questions and compare it to frozen v68 on separate test questions."""
import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


VOC = "voc_token_first"
CAPS = (288, 320, 352, 384, 416, 448, 480)
SEEDS = (103303, 103307)
DATA_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
DRAWS = 20000
BOOTSTRAP_SEED = 20261204


def read_json(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def freeze(path, text):
    """Publish only a complete file; a resumed or concurrent run must agree byte for byte."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(text.encode())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if tmp.read_bytes() != path.read_bytes():
                raise ValueError(f"Existing frozen output differs: {path}")
    finally:
        tmp.unlink()


def freeze_json(path, value):
    freeze(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load_stage(directory, n_questions, methods):
    ids = (directory / "ids.txt").read_text().splitlines()
    if len(ids) != n_questions or len(set(ids)) != n_questions:
        raise ValueError("Unexpected question count or duplicate question IDs")
    keys = {(q, s, m) for q in ids for s in SEEDS for m in methods}
    raw = (directory / "runs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    index = {(r["problem_id"], r["seed"], r["method"]): r for r in rows}
    summary = read_json(directory / "report" / "summary.json")
    if (len(rows) != len(keys) or set(index) != keys or set(summary["methods"]) != set(methods)
            or summary["runs_sha256"] != digest(raw)
            or summary["selected_ids_sha256"] != digest(("\n".join(ids) + "\n").encode())
            or summary["grader"] != "math" or summary["dataset_revision"] != DATA_REV):
        raise ValueError("Scored runs, question IDs or frozen scorer metadata differ")
    for q in ids:
        for s in SEEDS:
            hashes = {index[q, s, m]["think_sha"] for m in methods}
            if len(hashes) != 1 or not all(hashes):
                raise ValueError(f"Different thinking samples for {q} seed {s}")
    device = {r["device"] for r in rows}
    revisions = {r["model_revision"] for r in rows}
    if len(device) != 1 or len(revisions) != 1:
        raise ValueError("Device, dtype and reasoner must be constant across all rows")
    with (directory / "report" / "per_attempt.csv").open(newline="") as stream:
        grades = list(csv.DictReader(stream))
    keyed = {(r["problem_id"], int(r["seed"]), r["method"]): r for r in grades}
    if set(keyed) != keys or len(grades) != len(keys):
        raise ValueError("Scorer CSV has missing or duplicated attempts")
    for key, r in index.items():
        g = keyed[key]
        if (g["correct"] not in ("0", "1") or g["final_answer"] != r["final_answer"]
                or g["model_revision"] != r["model_revision"] or g["policy_version"] != r["policy_version"]
                or int(g["generated_tokens"]) != r["generated_tokens"] or float(g["wall_seconds"]) != r["wall_seconds"]
                or r["generated_tokens"] != sum(r[f] for f in ("think_tokens", "answer_tokens", "exit_tokens"))):
            raise ValueError(f"Score or token accounting disagrees for {key}")
    # Per-question averages across both seeds are the observations for inference.
    data = {}
    for m in methods:
        data[m] = np.array([[np.mean([float(keyed[q, s, m][field]) for s in SEEDS])
                            for field in ("correct", "generated_tokens", "wall_seconds")] for q in ids])
        summary_values = [summary["methods"][m][v] for v in ("accuracy", "generated_tokens", "wall_seconds")]
        if not np.allclose(data[m].mean(axis=0), summary_values, rtol=1e-10, atol=1e-10):
            raise ValueError(f"Means disagree with the frozen scorer for {m}")
    return ids, data, summary, next(iter(device))


def select(dev):
    methods = [VOC] + [f"fixed_cap_{cap}" for cap in CAPS]
    ids, data, summary, device = load_stage(dev, 24, methods)
    n = len(ids) * len(SEEDS)
    target = round(float(data[VOC][:, 1].sum()) * len(SEEDS))
    candidates = []
    for cap, method in zip(CAPS, methods[1:]):
        correct = round(float(data[method][:, 0].sum()) * len(SEEDS))
        tokens = round(float(data[method][:, 1].sum()) * len(SEEDS))
        gap = abs(tokens - target)
        candidates.append({
            "method": method, "cap": cap, "correct": correct, "attempts": n,
            "accuracy_pct": 100 * correct / n, "generated_tokens_per_attempt": tokens / n,
            "fixed_minus_v68_token_pct": 100 * (tokens / target - 1),
            "total_absolute_token_gap": gap, "within_tolerance": 20 * gap <= target,
        })
    eligible = [c for c in candidates if c["within_tolerance"]]
    if eligible:
        best = min(eligible, key=lambda c: (-c["correct"], c["total_absolute_token_gap"], c["cap"]))
    else:
        best = min(candidates, key=lambda c: (c["total_absolute_token_gap"], -c["correct"], c["cap"]))
    result = {
        "selected_method": best["method"], "selected_cap": best["cap"],
        "eligible_caps": [c["cap"] for c in eligible], "questions": len(ids), "seeds": SEEDS,
        "v68_mean_generated_tokens": target / n, "v68_accuracy_pct": 100 * float(data[VOC][:, 0].mean()),
        "candidates": candidates, "dev_runs_sha256": summary["runs_sha256"],
        "dev_ids_sha256": summary["selected_ids_sha256"], "device": device,
        "model_revision": summary["methods"][VOC]["model_revision"],
        "policies": {m: summary["methods"][m]["policy_version"] for m in (VOC, best["method"])},
    }
    freeze_json(dev / "selection.json", result)
    return result


def differences(voc, fixed):
    return np.stack((100 * (voc[..., 0] - fixed[..., 0]),
                     100 * (fixed[..., 1] / voc[..., 1] - 1),
                     voc[..., 2] - fixed[..., 2]), axis=-1)


def test_report(root):
    dev = root / "dev"
    directory = root / "test"
    if not (dev / "selection.json").exists():
        raise ValueError("Freeze the development selection before the test run")
    # Re-validation detects edits to the locked choice or the underlying dev measurements.
    selection = select(dev)
    fixed = selection["selected_method"]
    ids, data, summary, device = load_stage(directory, 100, [VOC, fixed])
    if set(ids) & set((dev / "ids.txt").read_text().splitlines()):
        raise ValueError("Development and test IDs overlap")
    if (device != selection["device"]
            or summary["methods"][VOC]["model_revision"] != selection["model_revision"]
            or any(summary["methods"][m]["policy_version"] != selection["policies"][m] for m in (VOC, fixed))):
        raise ValueError("The test model, policies or device differ from development")
    voc_data, fixed_data = data[VOC], data[fixed]
    point = differences(voc_data.mean(axis=0), fixed_data.mean(axis=0))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for offset in range(0, DRAWS, 500):
        indices = rng.integers(0, len(ids), size=(min(500, DRAWS-offset), len(ids)))
        draws.append(differences(voc_data[indices].mean(axis=1), fixed_data[indices].mean(axis=1)))
    lo, hi = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    token_sum = round(float(voc_data[:, 1].sum()) * len(SEEDS))
    fixed_sum = round(float(fixed_data[:, 1].sum()) * len(SEEDS))
    matched = 20 * abs(fixed_sum - token_sum) <= token_sum
    supported = bool(matched and lo[0] > 0)
    stops = {VOC: 0, fixed: 0}
    for raw_row in (directory / "runs.jsonl").read_text().splitlines():
        row = json.loads(raw_row)
        stops[row["method"]] += int(row["action"] == "stop")
    names = ["v68_minus_fixed_accuracy_pp", "fixed_minus_v68_tokens_pct_of_v68", "v68_minus_fixed_wall_seconds"]
    stats = {label: {"estimate": float(point[i]), "ci95": [float(lo[i]), float(hi[i])]}
             for i, label in enumerate(names)}
    result = {
        "selected_method": fixed, "dev_selection_sha256": digest((dev / "selection.json").read_bytes()),
        "test_ids_sha256": summary["selected_ids_sha256"], "test_runs_sha256": summary["runs_sha256"],
        "bootstrap": {"unit": "question", "draws": DRAWS, "seed": BOOTSTRAP_SEED, "interval": "percentile"},
        "methods": summary["methods"], "device": device, "paired_metrics": stats, "active_stops": stops,
        "budget_matched": matched, "accuracy_advantage_supported": supported,
    }
    freeze_json(directory / "comparison.json", result)
    if supported:
        conclusion = "The fixed cap met the cost tolerance, and the interval supports higher accuracy for v68 on this sample."
    elif matched:
        conclusion = "The fixed cap met the cost tolerance. The accuracy interval did not establish higher accuracy for v68."
    else:
        conclusion = "The measured costs fell outside the prescribed tolerance. This run cannot establish the matched-cost claim."
    lines = [
        "# Frozen v68 and the development-selected fixed cap", "",
        f"The 100 fresh MATH-500 questions were paired across both seeds ({SEEDS[0]}, {SEEDS[1]}) on {device}. "
        f"The fixed cap of {selection['selected_cap']} was selected on 24 other questions.", "",
        "| Method | Correct / attempts | Accuracy | Generated tokens / solve | Input + generated tokens / solve | Wall seconds / solve | Controller seconds / solve | Active STOPs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in (VOC, fixed):
        s = summary["methods"][m]
        lines.append(f"| {m} | {round(s['accuracy'] * s['attempts'])}/{s['attempts']} | {s['accuracy']:.1%} | "
                     f"{s['generated_tokens']:.2f} | {s['total_tokens']:.2f} | {s['wall_seconds']:.3f} | "
                     f"{s['controller_seconds']:.4f} | {stops[m]} |")
    lines += ["", "| Paired test contrast | Estimate | 95% interval |", "| --- | ---: | ---: |"]
    for i, label in enumerate(["v68 minus fixed accuracy (percentage points)",
                               "Fixed minus v68 generated tokens (% of v68)",
                               "v68 minus fixed end-to-end seconds per solve"]):
        lines.append(f"| {label} | {point[i]:+.2f} | [{lo[i]:+.2f}, {hi[i]:+.2f}] |")
    lines += ["", conclusion, "",
              "The cost gate allows the fixed cap to use 95–105% of v68's mean generated tokens. "
              "Intervals resample whole questions 20,000 times and keep both seeds and both methods together. "
              "End-to-end wall time includes controller overhead.", "",
              "[Development cap selection](../dev/selection.json) · [Per-attempt scores](report/per_attempt.csv) · "
              "[Comparison data](comparison.json)", ""]
    freeze(directory / "RESULTS.md", "\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["select", "report"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.operation == "select":
        print(select(args.root / "dev")["selected_method"])
    else:
        result = test_report(args.root)
        print(json.dumps({k: result[k] for k in ("selected_method", "budget_matched", "accuracy_advantage_supported")}))
