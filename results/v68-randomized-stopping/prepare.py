"""Freeze cohorts and a state-blind, cost-calibrated stopping schedule."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / "v68-fixed-budget-transfer"
SEEDS = (103303, 103307)
SPLIT_SEED = 20261205
TEST_SIZE = 100
METHODS = ("voc_token_first", "random_stop", "no_early_exit")
PRIOR_MANIFEST_SHA = "c16d37a627f40a7a6692a23654edfb1c8dd9959e6fed0139492b174437e40d23"
PRIOR_DEV_RUNS_SHA = "fe29e11cd370adbcc46b80929ea4e219da60bf73a5ce02e4bbbf9dbbeb0f2f0d"
DEPTHS = [37, 44, 51, 62, 80, 203, 239, 326]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Unexpected file hash: {path}")
    return data


def freeze(path, data):
    """Safely install a complete file; reproduce the exact bytes on a retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(data)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing frozen file differs: {path}")
    finally:
        tmp.unlink()


def ordered(items, salt, seed):
    def key(item):
        return digest(f"v68-random-stop-v1|{salt}|{seed}|{item}".encode())
    return sorted(items, key=key)


def allocate(ids, assigned, depths, phase, seed):
    """Select early schedules and distribute the empirical depths evenly."""
    eligible = ordered(ids, f"{phase}-eligible", seed)[:assigned]
    recipients = ordered(eligible, f"{phase}-recipients", seed)
    ranked_depths = ordered(depths, f"{phase}-depth-order", seed)
    scheduled = {qid: ranked_depths[i % len(ranked_depths)] for i, qid in enumerate(recipients)}
    return {qid: scheduled.get(qid) for qid in ids}


def make_plan(ids, methods, schedules):
    orders = list(permutations(methods))
    rows = []
    for i, qid in enumerate(ids):
        for j, seed in enumerate(SEEDS):
            # Alternate both evaluation orders in development; cycle all six in test.
            order = orders[(i + j * (len(orders) // 2)) % len(orders)]
            for method in order:
                depth = schedules[seed][qid] if method in {"random_early", "random_stop"} else None
                rows.append(dict(problem_id=qid, seed=seed, method=method, stop_depth=depth))
    return rows


def prepare_cohorts():
    previous = json.loads(checked(PRIOR / "cohorts.json", PRIOR_MANIFEST_SHA))
    old = previous["cohorts"]
    dev_bytes = checked(PRIOR / "dev/ids.txt", old["dev"]["ids_sha256"])
    dev_ids = dev_bytes.decode().splitlines()
    dev_questions = checked(PRIOR / "dev/questions.jsonl", old["dev"]["questions_jsonl_sha256"])
    prior_test = checked(PRIOR / "test/ids.txt", old["test"]["ids_sha256"]).decode().splitlines()
    excluded = set(previous["excluded_ids_sorted"]) | set(dev_ids) | set(prior_test)
    source = (ROOT / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots"
              / previous["revision"] / "test.jsonl")
    official = {}
    for line in checked(source, previous["dataset_file_sha256"]).splitlines():
        record = json.loads(line)
        qid = "math500:" + record["unique_id"]
        official[qid] = {"problem_id": qid, **{key: record[key] for key in ("problem", "subject", "level")}}
    if len(official) != 500 or len(dev_ids) != 24 or len(excluded) != 277 or not excluded <= official.keys():
        raise ValueError("Unexpected MATH-500 population or prior exposure")
    available = sorted(set(official) - excluded)
    random.Random(SPLIT_SEED).shuffle(available)
    test_ids = available[:TEST_SIZE]
    test_bytes = ("\n".join(test_ids) + "\n").encode()
    test_questions = "".join(json.dumps(official[q], ensure_ascii=False) + "\n" for q in test_ids).encode()
    freeze(HERE / "dev/ids.txt", dev_bytes)
    freeze(HERE / "dev/questions.jsonl", dev_questions)
    freeze(HERE / "test/ids.txt", test_bytes)
    freeze(HERE / "test/questions.jsonl", test_questions)
    manifest = {
        "dataset": previous["dataset"], "revision": previous["revision"],
        "dataset_sha256": previous["dataset_file_sha256"], "prior_manifest_sha256": PRIOR_MANIFEST_SHA,
        "prior_test_ids_sha256": old["test"]["ids_sha256"], "excluded_unique": len(excluded),
        "excluded_ids_sha256": digest(("\n".join(sorted(excluded)) + "\n").encode()),
        "eligible_before_test_selection": len(available), "split_seed": SPLIT_SEED,
        "sampling": "Shuffle the sorted unexposed IDs with random.Random(split_seed) and take the first 100.",
        "dev": {"count": len(dev_ids), "ids_sha256": digest(dev_bytes), "questions_sha256": digest(dev_questions)},
        "test": {"count": len(test_ids), "ids_sha256": digest(test_bytes), "questions_sha256": digest(test_questions)},
        "seeds": SEEDS, "cap": 512, "observed_dev_stop_depths": DEPTHS,
        "assignment": ("Rank IDs or depths by SHA-256 of UTF-8 v68-random-stop-v1|{salt}|{seed}|{item}. "
                       "Select the first k IDs with salt {phase}-eligible, reorder them with {phase}-recipients, "
                       "then assign the eight depths cyclically in {phase}-depth-order hash order. "
                       "Each unselected attempt receives no scheduled early stop. phase is dev or test."),
        "execution_order": ("For the ith question and jth inference seed, use permutation "
                            "(i + j * (n_orders // 2)) modulo n_orders, both indices zero-based. "
                            "Permutations use itertools.permutations in the stored method order."),
        "dev_method_order": ["random_early", "no_early_exit"], "test_method_order": METHODS,
    }
    freeze(HERE / "cohorts.json", encode(manifest))
    return dev_ids, test_ids


def development(dev_ids):
    prior_rows = (json.loads(line) for line in checked(PRIOR / "dev/runs.jsonl", PRIOR_DEV_RUNS_SHA).splitlines())
    v68 = {(r["problem_id"], r["seed"]): r for r in prior_rows if r["method"] == "voc_token_first"}
    if set(v68) != {(q, s) for q in dev_ids for s in SEEDS}:
        raise ValueError("Incomplete pinned development data")
    depths = sorted(r["answer_tokens"] for r in v68.values() if r["action"] == "stop")
    if depths != DEPTHS:
        raise ValueError("Unexpected empirical STOP distribution")
    schedules = {s: allocate(dev_ids, len(dev_ids), depths, "dev", s) for s in SEEDS}
    plan = make_plan(dev_ids, ("random_early", "no_early_exit"), schedules)
    freeze(HERE / "dev/plan.json", encode(plan))
    return plan, v68


def test_plan(dev_plan, v68, test_ids):
    raw = (HERE / "dev/runs.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    index = {(r["problem_id"], r["seed"], r["method"]): r for r in rows}
    expected = {(r["problem_id"], r["seed"], r["method"]) for r in dev_plan}
    if len(rows) != len(dev_plan) or set(index) != expected:
        raise ValueError("Incomplete or duplicated development attempts")
    totals = Counter()
    for planned in dev_plan:
        qid, seed, method = (planned[k] for k in ("problem_id", "seed", "method"))
        row = index[qid, seed, method]
        original = v68[qid, seed]
        depth = planned["stop_depth"]
        if (row["assigned_stop_depth"] != depth or row["generated_tokens"] <= 0
                or sum(row[key] for key in ("think_tokens", "answer_tokens", "exit_tokens")) != row["generated_tokens"]
                or any(row[key] != original[key] for key in ("think_sha", "device", "model_revision"))
                or len(row["think_sha"]) == 0):
            raise ValueError(f"Development run differs from its frozen pair or schedule: {(qid, seed, method)}")
        if row["action"] == "stop" and (depth is None or row["answer_tokens"] != depth):
            raise ValueError(f"Unexpected development stop: {(qid, seed, method)}")
        if depth is not None and row["answer_tokens"] > depth:
            raise ValueError(f"Scheduled stop exceeded: {(qid, seed, method)}")
        totals[method] += row["generated_tokens"]
    full, early = totals["no_early_exit"], totals["random_early"]
    target = sum(r["generated_tokens"] for r in v68.values())
    if full <= early:
        raise ValueError("Early scheduling did not reduce development token use")
    p_raw = Fraction(full - target, full - early)
    p = min(max(p_raw, Fraction(0)), Fraction(1))
    k = int(TEST_SIZE * p + Fraction(1, 2))
    schedules = {s: allocate(test_ids, k, DEPTHS, "test", s) for s in SEEDS}
    plan = make_plan(test_ids, METHODS, schedules)
    count = len(v68)
    calibration = {
        "dev_pairs": count, "v68_mean_generated_tokens": target / count,
        "full_mean_generated_tokens": full / count, "early_mean_generated_tokens": early / count,
        "mix_probability_unclipped": float(p_raw), "mix_probability": float(p),
        "mix_probability_exact": str(p), "scheduled_per_seed": k, "test_questions": TEST_SIZE,
        "development_expected_tokens_after_rounding": (full + (k / TEST_SIZE) * (early - full)) / count,
        "rule": ("p = clip((mean_full - mean_v68) / (mean_full - mean_random_early), 0, 1). "
                 "Assign a sub-512 stop depth to round-half-up(100 * p) test attempts per seed. "
                 "Calibration uses all generated tokens and no accuracy labels."),
        "dev_runs_sha256": digest(raw), "prior_v68_dev_runs_sha256": PRIOR_DEV_RUNS_SHA,
        "dev_plan_sha256": digest(encode(dev_plan)), "test_plan_sha256": digest(encode(plan)),
    }
    freeze(HERE / "dev/calibration.json", encode(calibration))
    freeze(HERE / "test/plan.json", encode(plan))
    print(json.dumps(calibration))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    phase = parser.parse_args().phase
    dev_ids, test_ids = prepare_cohorts()
    dev_plan, v68 = development(dev_ids)
    if phase == "test":
        test_plan(dev_plan, v68, test_ids)
    else:
        print(f"Frozen {len(dev_plan)} development attempts and {len(test_ids)} fresh test questions.")
