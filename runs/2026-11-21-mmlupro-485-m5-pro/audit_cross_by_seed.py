"""Audit the final Apple Metal cross-subject run without starting a model."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import portable_voc

RUN = Path("outputs/stochastic-mmlupro-numeric-cross-subject-v1-metal")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_batches(plan):
    for start in range(0, len(plan["ids"]), 8):
        ids = plan["ids"][start:start + 8]
        for seed in plan["seeds"]:
            yield RUN / "batches" / f"{start // 8:03d}-{seed}.json", ids, seed


def checked_batches(source, plan, registration, snapshot):
    counts = dict.fromkeys(plan["seeds"], 0)
    accepted = []
    for key, ids, seed in expected_batches(plan):
        path = source / key
        if not path.exists():
            continue
        recorded = read_json(path)
        if (recorded["ids"], recorded["seed"], recorded["registration"]) != (ids, seed, registration):
            raise ValueError(f"Batch identity or registration mismatch: {key}")
        if set(recorded["arms"]) != set(plan["arms"]):
            raise ValueError(f"Arm mismatch: {key}")
        if snapshot is not None and portable_voc.hash_file(path) != snapshot[str(key)]:
            raise ValueError(f"Batch checksum mismatch: {key}")
        for arm in recorded["arms"].values():
            if [(row["problem_id"], row["seed"]) for row in arm["rows"]] != [(q, seed) for q in ids]:
                raise ValueError(f"Row identity mismatch: {key}")
        counts[seed] += len(ids)
        accepted.append((key, ids, seed, recorded))
    if snapshot is not None and {str(key) for key, *_ in accepted} != set(snapshot):
        raise ValueError("Snapshot and verified batch files differ")
    return counts, accepted


def score(plan, batches, source, output):
    import numpy as np

    from stochastic_voc import mmlupro_cross_subject_online as study
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    cfg, _ = settings(study.ROOT / "controller.json")
    bank = {p.id: p for p in load_problems(cfg.data)[0]}
    if set(bank) != set(plan["ids"]) or len(bank) != 485:
        raise ValueError("Cohort and registration differ")
    counts = defaultdict(lambda: defaultdict(float))
    hits = {}
    sizes = defaultdict(list)
    block_differences = defaultdict(list)
    for key, ids, seed, saved in batches:
        block = {}
        sizes[seed].append(len(ids))
        for name, arm in saved["arms"].items():
            grades = [study.base.parent.regrade(row, bank[q])
                      for q, row in zip(ids, arm["rows"], strict=True)]
            block[name] = [grade for grade, _ in grades]
            correct = sum(grade for grade, _ in grades)
            generated = sum(tokens for _, tokens in grades)
            if generated != arm["generated"]:
                raise ValueError(f"Generated-token count mismatch: {key} {name}")
            if type(arm["submitted"]) is not int or arm["submitted"] <= 0:
                raise ValueError(f"Invalid submitted token count: {key} {name}")
            if not math.isfinite(arm["wall"]) or arm["wall"] <= 0:
                raise ValueError(f"Invalid measured time: {key} {name}")
            acc = counts[seed, name]
            for metric, increment in (
                ("correct", correct), ("generated", generated),
                ("input", arm["submitted"]), ("elapsed", arm["wall"])
            ):
                acc[metric] += increment
        for name in plan["arms"]:
            if name == "original70":
                continue
            delta = [x - y for x, y in zip(block[name], block["original70"], strict=True)]
            block_differences[seed, name].append(sum(delta))
            wins, losses = hits.get((seed, name), (0, 0))
            hits[seed, name] = wins + delta.count(1), losses + delta.count(-1)
    by_seed = {}
    n = len(bank)
    for seed in plan["seeds"]:
        by_seed[seed] = {}
        for name in plan["arms"]:
            c = counts[seed, name]
            by_seed[seed][name] = {
                "correct": int(c["correct"]),
                "accuracy_pct": 100 * c["correct"] / n,
                "generated_per_question": c["generated"] / n,
                "total_tokens_per_question": (c["input"] + c["generated"]) / n,
                "measured_seconds_per_question": c["elapsed"] / n,
            }
    comparisons = {}
    for name in plan["arms"]:
        if name == "original70":
            continue
        per_seed = {}
        for seed, arms in by_seed.items():
            candidate, baseline = arms[name], arms["original70"]
            block_sizes = np.asarray(sizes[seed])
            resamples = np.random.default_rng(102547).integers(
                len(block_sizes), size=(20_000, len(block_sizes))
            )
            resampled_delta = 100. * np.asarray(block_differences[seed, name])[resamples].sum(axis=1)
            resampled_delta /= block_sizes[resamples].sum(axis=1)
            wins, losses = hits[seed, name]
            if wins - losses != candidate["correct"] - baseline["correct"]:
                raise ValueError(f"Paired and aggregate counts disagree: {seed} {name}")
            per_seed[seed] = {
                "accuracy_delta_pp": 100 * (candidate["correct"] - baseline["correct"]) / n,
                "accuracy_delta_paired_ci95_pp": np.quantile(resampled_delta, [.025, .975]).tolist(),
                "paired_corrected": wins,
                "paired_spoiled": losses,
                **{
                    f"{metric}_saving_pct": 100 * (1 - candidate[metric] / baseline[metric])
                    for metric in ("generated_per_question", "total_tokens_per_question",
                                   "measured_seconds_per_question")
                },
            }
        overall_gen_saving = 100 * (1 - sum(counts[seed, name]["generated"] for seed in plan["seeds"])
                                   / sum(counts[seed, "original70"]["generated"] for seed in plan["seeds"]))
        compares = {
            "per_seed": per_seed,
            "accuracy_gate_each_seed": all(c["accuracy_delta_pp"] >= 0.10 for c in per_seed.values()),
            "overall_generated_saving_pct": overall_gen_saving,
            "generated_saving_target_met": overall_gen_saving >= 50,
        }
        comparisons[name] = compares
    hashes = {str(key): portable_voc.hash_file(source / key) for key, *_ in batches}
    report = {
        "questions_per_seed": n,
        "regraded_outputs": n * len(plan["seeds"]) * len(plan["arms"]),
        "batch_sha256": hashes,
        "metrics_by_seed": by_seed,
        "comparisons_vs_original70": comparisons,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "batch_sha256"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing outputs/ for the exported run")
    parser.add_argument("--audit-output", type=Path, help="Write score report, only if all batches are complete")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.audit_output.resolve() if args.audit_output else None
    import os
    os.chdir(portable_voc.ROOT)
    registration = portable_voc.hash_file(portable_voc.ROOT / portable_voc.CROSS)
    plan = portable_voc.verify_inputs(portable_voc.CROSS, registration)
    manifest = read_json(source / RUN / "manifest.json")
    if manifest["registration"] != registration:
        raise ValueError("Manifest uses a different experiment registration")
    snapshot = source / "CHECKPOINT_BATCH_SHA256.json"
    snapshot_hashes = read_json(snapshot) if snapshot.exists() else None
    counts, batches = checked_batches(source, plan, registration, snapshot_hashes)
    print(json.dumps({"manifest_status": manifest["status"], "runtime_errors": manifest["errors"],
                      "verified_batches": len(batches), "questions_by_seed": counts,
                      "target_per_seed": len(plan["ids"])}))
    if args.audit_output is not None:
        if (manifest["status"] != "complete" or manifest["errors"]
                or manifest["states"] != manifest["target"]
                or any(n != len(plan["ids"]) for n in counts.values())):
            parser.exit(1, "Complete manifest and all registered batches are required for scoring.\n")
        portable_voc.bridge()
        score(plan, batches, source, output)


if __name__ == "__main__":
    main()
