"""Audit an eight-training-question hardware check without scoring answers."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.backbone_runtime import PROFILES, profile_for
from scripts.repeated_pilot_design import BANK, CAPS, FINAL_CAP, sample_seed
from scripts.run_backbone_preflight import verified_rows
from scripts.run_repeated_pilot import hidden_hash, prefix_hash
from voc_controller.pipeline import read_jsonl, write_json


def audit(root, destination):
    root, destination = Path(root), Path(destination)
    output = root / "runs/deepseek8b-preflight"
    manifest = json.loads((output / "manifest.json").read_text())
    require(manifest["status"] == "complete_preflight_only", "Incomplete preflight")
    require(not manifest["fixture_only"] and not manifest["evaluation_labels_read"], "Wrong evidence scope")
    profile = profile_for(manifest["model_id"])
    require(manifest["revision"] == profile["revision"], "Changed model revision")
    require(manifest["profile_sha256"] == digest(PROFILES), "Changed profile registry")
    require(manifest["bank_sha256"] == digest(BANK / "manifest.json"), "Changed bank")
    roster = [r["id"] for r in read_jsonl(BANK / "train.jsonl")[:8]]
    require(manifest["training_ids"] == roster, "Not the eight reserved training questions")
    prefixes = verified_rows(output, manifest)
    for filename, field in (("hidden.npy", "hidden_sha256"), ("outcomes.jsonl", "outcomes_sha256")):
        require(digest(output / filename) == manifest[field], "Changed raw artifact")
    hidden = np.load(output / "hidden.npy", allow_pickle=False)
    require(hidden.shape == (8, profile["hidden_size"]) and np.isfinite(hidden).all(), "Invalid hidden states")
    require(hidden_hash(hidden) == manifest["hidden_array_sha256"], "Changed feature array")
    rows = read_jsonl(output / "outcomes.jsonl")
    require([r["id"] for r in rows] == roster, "Changed outcome roster")
    unique = aliases = tokens = truncated = 0
    for row, prefix in zip(rows, prefixes, strict=True):
        require(prefix_hash(row) == prefix["prefix_sha256"] == row["prefix_sha256"], "Changed exact prefix")
        require(0 < len(row["prefix_ids"]) <= 128 and len(row["rollouts"]) == 1, "Invalid acquisition shape")
        require(row["prefix_seed"] == sample_seed(row["id"], -1, 128, "prefix"), "Changed prefix seed")
        actions = row["rollouts"][0]
        require([a["cap"] for a in actions] == list(CAPS), "Missing action")
        for action in actions:
            require(action["repeat"] == 0 and len(action["reason_ids"]) <= action["cap"] - 128,
                    "Invalid repetition or reasoning length")
            require(len(action["final_ids"]) <= FINAL_CAP, "Invalid final length")
            require(action["full_generated_tokens"] == len(row["prefix_ids"]) + len(action["reason_ids"]) +
                    len(action["final_ids"]), "Incomplete generated-token accounting")
            if action.get("aliased_stop"):
                require(row["prefix_finish"] != "length" and action["cap"] != 128, "Invalid STOP alias")
                for key in ("reason_ids", "final_ids", "final_text", "full_generated_tokens", "final_finish"):
                    require(action[key] == actions[0][key], "Changed aliased output")
                aliases += 1
            else:
                for stage in ("reason", "final"):
                    require(action[stage + "_seed"] == sample_seed(row["id"], 0, action["cap"], stage),
                            "Changed independent action RNG")
                unique += 1
                tokens += action["full_generated_tokens"]
                truncated += action["final_finish"] == "length"
    require(tokens == manifest["full_generated_tokens"], "Changed aggregate cost")
    for stage in ("prefix", "features", "outcomes"):
        require((root / f"runtime/{stage}-exit-code.txt").read_text().strip() == "0", "Stage failed")
        timing = manifest["stages"][stage]
        require(timing["finished_epoch"] > timing["started_epoch"], "Invalid stage timing")
    require(manifest["stages"]["prefix"]["finished_epoch"] < manifest["stages"]["features"]["started_epoch"] <
            manifest["stages"]["features"]["finished_epoch"] < manifest["stages"]["outcomes"]["started_epoch"],
            "Stages overlap")
    with (root / "runtime/gpu-memory.csv").open() as stream:
        memory = list(csv.DictReader(stream, skipinitialspace=True))
    peak = max(int(r["memory.used [MiB]"].split()[0]) for r in memory)
    report = dict(status="audited_preflight_only", observed_utc=datetime.now(timezone.utc).isoformat(),
                  model_id=manifest["model_id"], revision=manifest["revision"], questions=8, repeats=1,
                  action_records=unique+aliases, independently_generated_actions=unique, stop_aliases=aliases,
                  full_generated_tokens=tokens, final_cap_hits_nonaliased=truncated,
                  hidden_shape=list(hidden.shape), whole_gpu_sampled_peak_mib=peak, memory_samples=len(memory),
                  memory_scope="nvidia-smi whole-device samples every two seconds; sampled peak, not an exact instantaneous maximum",
                  stage_seconds={k:v["wall_seconds"] for k,v in manifest["stages"].items()},
                  no_answer_grading=True, performance_claim=False, source_commit=manifest["source_commit"],
                  raw_sha256={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()})
    require(not destination.exists(), "Preserve prior audit")
    write_json(destination, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.destination), indent=2))
