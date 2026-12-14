"""Run one contiguous block of the frozen 50-question MATH-500 evaluation."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from voc_baseline import runner
from voc_baseline.config import load_config
from voc_baseline.data import load_problems
from voc_controller import pipeline
from voc_controller.compare import compare


IDS_SHA256 = "4aa05ffb293f3bb49114743560b1cab682624708d7b4487ce64512f52fe369bb"


def ordered_ids(path):
    data = Path(path).read_bytes()
    ids = data.decode().splitlines()
    if hashlib.sha256(data).hexdigest() != IDS_SHA256 or len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Expected the committed ordered list of 50 distinct test questions")
    return ids


def select(config, ids, start, stop):
    if (config.source, config.split, config.partition, config.seed) != ("math500", "test", "all", 42):
        raise ValueError("Expected the seed-42 MATH-500 test cohort")
    cohort, metadata = load_problems(replace(config, limit=len(ids)))
    if [p.id for p in cohort] != ids or metadata["ids"] != ids or metadata["resolved_revision"] != config.revision:
        raise ValueError("The native loader's ordered questions or revision differ from the sealed cohort")
    return cohort[start:stop], {**metadata, "ids": ids[start:stop]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["baseline", "comparison"])
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True, help="Inclusive zero-based offset")
    parser.add_argument("--stop", type=int, required=True, help="Exclusive zero-based offset")
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/math500_full_answer_eval.json"))
    parser.add_argument("--comparison-config", type=Path, default=Path("configs/math500_compare.json"))
    parser.add_argument("--models", nargs=2, type=Path, default=[
        Path("artifacts/gain-study-20261109/run/models/gain-cost-0.1.json"),
        Path("artifacts/gain-study-20261109/run/models/confidence-0.1.json")])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = ordered_ids(args.ids)
    if args.start not in range(0, 50, 10) or args.stop != args.start + 10:
        parser.error("Choose one of the five prespecified ten-question blocks")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    native_path = args.baseline_config
    if args.method == "comparison":
        spec = json.loads(args.comparison_config.read_bytes())
        native_path = args.comparison_config.parent / spec["run_config"]
    config = load_config(native_path)
    config.data.limit = args.stop - args.start
    problems, metadata = select(config.data, ids, args.start, args.stop)
    # Route only this process's data-selection call to the checked slice. The
    # native solvers retain their prompts, seeds, grading, timekeeping and source hashes.
    selected = (problems, metadata)
    if args.method == "baseline":
        with patch.object(runner, "load_problems", return_value=selected):
            result = runner.run(config, args.output)
        ready = all(row["score_ready_for_reporting"] for row in result["summary"])
    else:
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, "load_problems", return_value=selected):
            settings_path = Path(tmp) / "comparison.json"
            spec["run_config"] = "math500_shard_data.json"
            pipeline.write_json(Path(tmp) / spec["run_config"], config.to_dict())
            pipeline.write_json(settings_path, spec)
            result = compare(settings_path, args.models, args.output, meta=True)
        ready = result["score_ready_for_reporting"]
    pipeline.write_json(args.output / "selection.json", dict(
        method=args.method, start=args.start, stop=args.stop, ordered_ids_sha256=IDS_SHA256,
        ids=metadata["ids"], dataset_revision=metadata["resolved_revision"], selection_seed=config.data.seed,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if not ready:
        raise RuntimeError("Native run completed with errors; inspect its manifest and records")


if __name__ == "__main__":
    main()
