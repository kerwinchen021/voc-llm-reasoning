"""Reproduce the CPU-only prompt contract checks without loading model weights."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.audit_compare_study import digest, require
from scripts.backbone_runtime import PROFILES, prepare_prompt, verify_snapshot
from scripts.repeated_pilot_design import BANK, COUNTS, validate_bank
from voc_baseline.inference import HFBackend
from voc_controller.pipeline import read_jsonl, write_json


def must_reject(function, message):
    try:
        function()
    except ValueError:
        return
    raise ValueError(message)


def audit(cache, destination):
    from transformers import AutoTokenizer

    validate_bank()
    destination = Path(destination)
    require(not destination.exists(), "Preserve the previous audit")
    questions = [r["question"] for role in COUNTS for r in read_jsonl(BANK / (role + ".jsonl"))]
    profiles = json.loads(PROFILES.read_text())["models"]
    checks = []
    for profile in profiles:
        directory = Path(cache) / profile["model_id"].replace("/", "--") / profile["revision"]
        verify_snapshot(profile, directory)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        legacy = object.__new__(HFBackend)
        legacy.tokenizer = tokenizer
        max_length = 0
        for question in questions:
            ids = prepare_prompt(tokenizer, profile, question)
            require(ids.count(profile["think_open_ids"][0]) == 1, "Duplicate reasoning opening")
            if profile["model_type"] == "qwen3":
                require(ids == legacy.prepare(question), "Changed legacy Qwen prompt tokens")
            max_length = max(max_length, len(ids))
        drift = copy.deepcopy(profile)
        drift["chat_template_sha256"] = "0" * 64
        must_reject(lambda: prepare_prompt(tokenizer, drift, questions[0]), "Template drift was accepted")
        wrong_mode = copy.deepcopy(profile)
        wrong_mode["prefix_adapter_required"] = (
            "append_think_open" if profile["prefix_adapter_required"] == "native_think_open" else "native_think_open")
        must_reject(lambda: prepare_prompt(tokenizer, wrong_mode, questions[0]), "Wrong opening mode was accepted")
        checks.append(dict(model_id=profile["model_id"], revision=profile["revision"],
                           questions_checked=len(questions), exact_roundtrip=True, single_reasoning_open=True,
                           qwen_legacy_prompt_equivalence=profile["model_type"] == "qwen3",
                           max_prompt_tokens=max_length, template_drift_rejected=True,
                           wrong_opening_mode_rejected=True))
    report = dict(status="passed_cpu_prompt_contract", captured_utc=datetime.now(timezone.utc).isoformat(),
                  gpu_performance_tested=False, model_weights_loaded=False, profile_sha256=digest(PROFILES),
                  adapter_sha256=digest(Path(__file__).with_name("backbone_runtime.py")),
                  audit_script_sha256=digest(__file__), models=checks)
    destination.mkdir(parents=True)
    write_json(destination / "AUDIT.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.destination), indent=2))
