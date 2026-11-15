"""Separate-process GPU checks on training questions, without performance claims.

Run prefix, features, and outcomes as separate commands so only one solver copy
occupies the GPU at a time. This is a hardware/prompt check, not an evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.backbone_runtime import PROFILES, PinnedFrozenFeatures, PinnedVLLMBackend, profile_for
from scripts.repeated_pilot_design import BANK, validate_bank
from scripts.run_repeated_pilot import check_deadline, collect_actions, features, hidden_hash, prefix_hash, prefixes
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_controller.pipeline import read_jsonl, write_json


def write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def verified_rows(output, manifest):
    require(digest(output / "prefixes.jsonl") == manifest["prefixes_sha256"], "Changed preflight prefixes")
    rows = read_jsonl(output / "prefixes.jsonl")
    require([r["id"] for r in rows] == manifest["training_ids"], "Changed preflight roster")
    require(all(prefix_hash(r) == r["prefix_sha256"] for r in rows), "Changed exact prefix")
    return rows


def run(output, stage, model_id, deadline):
    check_deadline(deadline)
    cfg = validate_bank()
    profile = profile_for(model_id)
    output = Path(output)
    started = time.time()
    if stage == "prefix":
        output.mkdir(parents=True, exist_ok=False)
        # Remove answers before recording or passing questions to the backend.
        bank = [dict(id=r["id"], question=r["question"]) for r in read_jsonl(BANK / "train.jsonl")[:8]]
        manifest = dict(status="running", purpose="training-question hardware preflight; not performance evidence",
                        model_id=model_id, revision=profile["revision"], profile_sha256=digest(PROFILES),
                        source_commit=Path("SOURCE_COMMIT").read_text().strip(),
                        bank_sha256=digest(BANK / "manifest.json"), training_ids=[r["id"] for r in bank],
                        evaluation_labels_read=False, instance_id=os.environ.get("VAST_CONTAINERLABEL"),
                        started_epoch=started, stages={}, fixture_only=False)
        write_json(output / "manifest.json", manifest)
    else:
        manifest = json.loads((output / "manifest.json").read_text())
        require(manifest["model_id"] == model_id and manifest["revision"] == profile["revision"] and
                manifest["profile_sha256"] == digest(PROFILES) and
                manifest["bank_sha256"] == digest(BANK / "manifest.json"), "Changed preflight contract")
        require(manifest["source_commit"] == Path("SOURCE_COMMIT").read_text().strip(), "Changed stage source")
        require(stage not in manifest["stages"], "Preserve completed stage")
        require("prefix" in manifest["stages"], "Prefixes must be collected first")
        if stage == "outcomes":
            require("features" in manifest["stages"], "Extract features before collecting outcomes")
            require(digest(output / "hidden.npy") == manifest["hidden_sha256"], "Changed feature array")
        rows = verified_rows(output, manifest)
    try:
        if stage == "features":
            extractor = PinnedFrozenFeatures(model_id, profile["revision"])
            check_deadline(deadline)
            hidden, timing = features(extractor, rows)
            require(hidden.shape == (len(rows), profile["hidden_size"]), "Wrong feature shape")
            np.save(output / "hidden.npy", hidden)
            write_json(output / "feature-timing.json", timing)
            manifest.update(feature_model=extractor.metadata, hidden_sha256=digest(output / "hidden.npy"),
                            hidden_array_sha256=hidden_hash(hidden))
        else:
            backend = PinnedVLLMBackend(
                ModelConfig(id=model_id, revision=profile["revision"], device="cuda", dtype="float16", local_files_only=True),
                SamplingConfig(**cfg["sampling"]))
            check_deadline(deadline)
            if stage == "prefix":
                rows = prefixes(backend, bank)
                write_rows(output / "prefixes.jsonl", rows)
                manifest.update(backend=backend.metadata, prefixes_sha256=digest(output / "prefixes.jsonl"))
            else:
                require(backend.metadata == manifest["backend"], "Changed generation backend across stages")
                timings = []
                collect_actions(backend, rows, 1, deadline, timings)
                write_rows(output / "outcomes.jsonl", rows)
                write_json(output / "outcome-timings.json", timings)
                manifest.update(outcomes_sha256=digest(output / "outcomes.jsonl"),
                                full_generated_tokens=sum(a["full_generated_tokens"] for r in rows
                                    for repeat in r["rollouts"] for a in repeat if not a.get("aliased_stop")))
        import torch
        manifest["stages"][stage] = dict(started_epoch=started, finished_epoch=time.time(),
                                          wall_seconds=time.time()-started,
                                          torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                          torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                          memory_scope="This Python process only; vLLM worker memory is excluded")
        manifest["status"] = "complete_preflight_only" if stage == "outcomes" else "awaiting_next_process"
    except BaseException as exc:
        manifest.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["last_updated_epoch"] = time.time()
        write_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--stage", choices=("prefix", "features", "outcomes"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.stage, args.model, args.deadline_epoch), indent=2))
