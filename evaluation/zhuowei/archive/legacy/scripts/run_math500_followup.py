"""Run one preselected ten-question block of the 50-question MATH-500 extension."""

import argparse
import hashlib
import json
import os
import random
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Use only the local, revision-checked dataset and model snapshots.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from voc_baseline import runner
from voc_baseline.config import load_config
from voc_baseline.data import load_problems
from voc_controller import pipeline
from voc_controller.compare import compare, comparison_input_hashes


DATA_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
TEST_SHA = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
PRIOR_SHA = "4aa05ffb293f3bb49114743560b1cab682624708d7b4487ce64512f52fe369bb"
NATIVE_FILES = {
    "configs/math500_full_answer_eval.json": "8bb332ede0ee2abab8dbad6d0e3d9c9eec6ca2548711a0f3f31c6c0284ba4854",
    "configs/math500_compare.json": "92011dee2d05105e1e4c2adab7e479f7c7a1770b9612c19f01b4dc4c77765f50",
    "artifacts/gain-study-20261109/run/models/gain-cost-0.1.json": "2c2d363be7a6ccc94e9fad3b6e4f49ef4a170f3b3284544e49bd31c260d1a4b6",
    "artifacts/gain-study-20261109/run/models/confidence-0.1.json": "f3709bd7ffd5c8b096f582ef6e40680ed467e73ea6c4c18bd9fca25e0f728172",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def id_list_bytes(ids):
    return ("\n".join(ids) + "\n").encode()


def cohort_plan(mode, previous_ids, test_jsonl):
    raw = test_jsonl.read_bytes()
    previous = previous_ids.read_bytes()
    if digest(raw) != TEST_SHA or digest(previous) != PRIOR_SHA:
        raise ValueError("Source MATH-500 snapshot or original ordered sample has changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    random.Random(42).shuffle(rows)
    ids = ["math500:" + row["unique_id"] for row in rows]
    if len(set(ids)) != len(ids) or len(ids) != 500 or id_list_bytes(ids[:50]) != previous:
        raise ValueError("Original 50 differ from the official seed-42 ordered split")
    tail = [i for i, row in enumerate(rows[50:], start=50) if mode == "random" or row["level"] in (4, 5)]
    return rows, [ids[i] for i in tail[:50]]


def completed(output, selection):
    if not output.exists() or not any(output.iterdir()):
        return False
    sidecar = output / "selection.json"
    if not sidecar.is_file():
        raise ValueError(f"Partial or unrelated run exists in {output}; preserve it and use a fresh path")
    saved = json.loads(sidecar.read_text())
    manifest = json.loads((output / "manifest.json").read_bytes())
    summary = json.loads((output / "summary.json").read_bytes())
    if saved != selection or manifest["status"] != "complete" or manifest["dataset"]["ids"] != selection["ids"]:
        raise ValueError(f"Completed block does not match trial selection in {output}")
    if selection["method"] == "comparison":
        ready = summary["score_ready_for_reporting"] and summary["inputs_sha256"] == comparison_input_hashes(output)
    else:
        ready = len(summary) == 2 and all(r["score_ready_for_reporting"] and r["attempts"] == 10 for r in summary)
        records = [json.loads(line) for line in (output / "records.jsonl").read_bytes().splitlines()]
        expected = [(q, b, 42) for b in (256, 768) for q in selection["ids"]]
        ready = ready and [(r["problem_id"], r["reasoning_budget"], r["seed"]) for r in records] == expected
    if not ready:
        raise ValueError(f"Saved block is not reportable: {output}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("random", "hard"))
    parser.add_argument("--method", required=True, choices=("plan", "check", "baseline", "comparison"))
    for name in ("previous-ids", "test-jsonl"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows, ids = cohort_plan(args.mode, args.previous_ids, args.test_jsonl)
    if args.method == "plan":
        print("\n".join(ids))
        return
    if args.ids is None or args.ids.read_bytes() != id_list_bytes(ids):
        raise ValueError("New ID list must match the predeclared ordered extension cohort")
    for name, sha in NATIVE_FILES.items():
        if digest(Path(name).read_bytes()) != sha:
            raise ValueError(f"Frozen inference configuration or controller has changed: {name}")
    config = load_config(Path("configs/math500_full_answer_eval.json"))
    config.data.limit = 10
    # The digest-verified official raw file pins the revision offline. Native
    # datasets, formatting, fingerprinting and seed-42 shuffle still execute.
    with patch("huggingface_hub.HfApi.dataset_info", return_value=SimpleNamespace(sha=DATA_REV)):
        problems, metadata = load_problems(replace(config.data, limit=None))
    official = [("math500:" + r["unique_id"],r["problem"],r["answer"]) for r in rows]
    if ([(p.id, p.question, p.answer) for p in problems] != official
            or metadata["fingerprint"] != "f3124375297911ba"):
        raise ValueError("Native cached MATH-500 data differ from the original experiment")
    if args.method == "check":
        print(f"Validated {len(ids)} extension questions against the official pinned split.")
        return
    if args.start not in range(0,50,10) or args.stop != args.start + 10 or args.output is None:
        parser.error("Supply a ten-question block with zero-based --start/--stop and an --output")
    block = ids[args.start:args.stop]
    selection = dict(mode=args.mode, method=args.method, start=args.start, stop=args.stop,
                     ids=block, previous_ids_sha256=PRIOR_SHA, ordered_ids_sha256=digest(id_list_bytes(ids)),
                     dataset_revision=DATA_REV, selection_seed=42, test_jsonl_sha256=TEST_SHA,
                     runner_sha256=digest(Path(__file__).read_bytes()))
    if completed(args.output, selection):
        print(f"Verified completed block {args.output}")
        return
    indexed = {p.id:p for p in problems}
    selected = ([indexed[q] for q in block], dict(metadata, ids=block))
    if args.method == "baseline":
        with patch.object(runner, "load_problems", return_value=selected):
            result = runner.run(config, args.output)
        ready = all(r["score_ready_for_reporting"] for r in result["summary"])
    else:
        spec = json.loads(Path("configs/math500_compare.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "load_problems", return_value=selected):
            settings = Path(tmp) / "comparison.json"
            spec["run_config"] = "math500_shard_data.json"
            pipeline.write_json(Path(tmp) / spec["run_config"], config.to_dict())
            pipeline.write_json(settings, spec)
            models = [Path(name) for name in NATIVE_FILES if name.startswith("artifacts/")]
            result = compare(settings, models, args.output, meta=True)
        ready = result["score_ready_for_reporting"]
    if not ready:
        raise RuntimeError(f"Native run not reportable; inspect {args.output}")
    sidecar = args.output / "selection.tmp"
    pipeline.write_json(sidecar, selection)
    sidecar.replace(args.output / "selection.json")


if __name__ == "__main__":
    main()
