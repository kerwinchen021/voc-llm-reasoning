"""Audit and fit only the fixed 512-question training acquisition."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.nonlinear_signal_model import train
from scripts.repeated_pilot_design import CAPS, FINAL_CAP, sample_seed
from scripts.run_repeated_pilot import prefix_hash, hidden_hash
from scripts.signal_scale_design import BANK, COUNTS, REPEATS, validate_bank
from voc_controller.pipeline import read_jsonl, write_json

PROTOCOL = Path("artifacts/nonlinear-signal-preparation-20261114/PROTOCOL.json")


def run(source: Path, output: Path):
    require(not output.exists(), "Preserve earlier diagnostic output")
    started = time.perf_counter()
    original = validate_bank()
    config = json.loads(PROTOCOL.read_text())
    require(config["source_model_module_sha256"] == digest(Path("scripts/nonlinear_signal_model.py")), "Changed prospective candidate implementation")
    require(config["training_bank_sha256"] == digest(BANK / "train.jsonl"), "Changed training bank")
    manifest = json.loads((source / "manifest.json").read_text())
    require(manifest["status"] == "complete" and manifest["fixture_only"] is False, "Require complete real acquisition")
    require(manifest["registered_sha256"] == digest(BANK / "manifest.json"), "Wrong original acquisition")
    for suffix, key in ((".jsonl", "sha256"), ("-hidden.npy", "hidden_sha256"), ("-seals.jsonl", "seals_sha256")):
        require(digest(source / ("train" + suffix)) == manifest["train_" + key], "Changed training artifact")
    rows = read_jsonl(source / "train.jsonl")
    bank = read_jsonl(BANK / "train.jsonl")
    hidden = np.load(source / "train-hidden.npy", allow_pickle=False)
    require(len(rows) == COUNTS["train"] and [r["id"] for r in rows] == [r["id"] for r in bank], "Wrong training roster")
    require(len(hidden) == len(rows) and np.isfinite(hidden).all(), "Invalid features")
    for row, registered in zip(rows, bank, strict=True):
        require(row["question"] == registered["question"] and prefix_hash(row) == row["prefix_sha256"], "Changed training prefix")
        require(row["prefix_seed"] == sample_seed(row["id"], -1, 128, "prefix"), "Changed prefix seed")
        require(len(row["rollouts"]) == REPEATS["train"], "Wrong repeat count")
        for repeat, actions in enumerate(row["rollouts"]):
            require([a["cap"] for a in actions] == list(CAPS), "Wrong action menu")
            for action in actions:
                if action.get("aliased_stop"):
                    require(row["prefix_finish"] != "length", "Invalid STOP alias")
                    for key in ("reason_ids", "final_ids", "final_text", "full_generated_tokens"):
                        require(action[key] == actions[0][key], "Changed STOP alias")
                else:
                    require(action["reason_seed"] == sample_seed(row["id"], repeat, action["cap"], "reason") and
                            action["final_seed"] == sample_seed(row["id"], repeat, action["cap"], "final"), "Changed action seed")
                require(action["repeat"] == repeat and len(action["reason_ids"]) <= action["cap"] - 128 and
                        len(action["final_ids"]) <= FINAL_CAP, "Invalid action length")
                require(action["full_generated_tokens"] == len(row["prefix_ids"]) + len(action["reason_ids"]) + len(action["final_ids"]), "Invalid full-output cost")
    seals = read_jsonl(source / "train-seals.jsonl")
    size = original["batch_size"]
    require([s["offset"] for s in seals] == list(range(0, len(rows), size)), "Incomplete training seals")
    for seal in seals:
        start = seal["offset"]; batch = rows[start:start + size]
        require(seal["role"] == "train" and seal["ids"] == [r["id"] for r in batch], "Changed sealed training roster")
        require(seal["prefix_sha256"] == [r["prefix_sha256"] for r in batch], "Changed sealed prefix")
        require(seal["hidden_sha256"] == hidden_hash(hidden[start:start + size]), "Changed sealed training states")
        require(seal["sealed_epoch"] <= min(r["outcomes_started_epoch"] for r in batch), "Late training feature seal")
    audited = datetime.now(timezone.utc).isoformat()
    # Only training answers are used. No validation acquisition or answer file
    # is opened anywhere in this program.
    model = train(rows, hidden, {r["id"]: r["answer"] for r in bank}, config)
    output.mkdir(parents=True)
    write_json(output / "model.json", model)
    report = {k: v for k, v in model.items() if k != "heads"}
    report.update(protocol_sha256=digest(PROTOCOL), model_sha256=digest(output / "model.json"),
                  training_source_sha256={"train" + suffix: digest(source / ("train" + suffix)) for suffix in (".jsonl", "-hidden.npy", "-seals.jsonl")},
                  audit_passed_utc=audited, finished_utc=datetime.now(timezone.utc).isoformat(),
                  total_s=time.perf_counter() - started,
                  versions={p: version(p) for p in ("numpy", "scikit-learn", "scipy")})
    write_json(output / "DIAGNOSTIC.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = run(a.source, a.output)
    print(json.dumps({key: r[key] for key in ("status", "chosen", "cv_relative_gain_mse_improvement", "cv_utility_delta", "training_gate_passed", "fresh_validation_required")}, indent=2))
