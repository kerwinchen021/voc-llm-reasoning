"""Registered external-control selection and trace verification; no GPU imports."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from scripts.audit_compare_study import digest, require
from scripts.deer_upstream import PIN, final_answers, summarize_tokens, verified_source
from scripts.paired_flip_stopping import upper_hull, mixture
from scripts.repeated_pilot_design import BANK, COUNTS, REPEATS, FINAL_CAP, validate_bank
from voc_baseline.grading import grade_answer
from voc_controller.pipeline import read_jsonl

REGISTRATION = BANK / "external-controls.json"


def registered():
    config = json.loads(REGISTRATION.read_text())
    require(config["upstream_commit"] == PIN, "Changed external source pin")
    require(config["repeats"] == 2 and config["final_answer_cap"] == FINAL_CAP,
            "Changed repeat or answer allowance")
    require(config["grader"] == "numeric_v2", "Changed registered grader")
    verified_source()
    return config


def menu(config):
    return {f"deer-matched-{cap}-{threshold:g}": dict(cap=cap, threshold=threshold, mode="matched")
            for cap in config["thinking_caps"] for threshold in config["thresholds"]}


def seal(path, value):
    """An exclusive, durable record precedes every external-method invocation."""
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def audit_case(path, bank, setting, repeat, lock_hash=None):
    path = Path(path)
    before = json.loads(path.with_suffix(".seal.json").read_text())
    manifest = json.loads((path / "manifest.json").read_text())
    require(before["setting"] == setting and before["repeat"] == repeat,
            "Changed sealed external setting")
    require(before["registration_sha256"] == digest(REGISTRATION), "Changed external registration")
    require(before["ids"] == [q["id"] for q in bank], "Changed external roster")
    require(before["validation_lock_sha256"] == lock_hash, "Unfrozen external evaluation")
    require(manifest["status"] == "complete" and manifest["fixture_only"] is False,
            "Refuse incomplete or fixture external evidence")
    require(manifest["upstream"] == verified_source(), "Changed upstream provenance")
    require(all(manifest[k] == v for k, v in setting.items()) and manifest["repeat"] == repeat,
            "Runtime external settings differ from seal")
    require(before["sealed_epoch"] <= manifest["started_epoch"] <= manifest["finished_epoch"],
            "External run started before sealing")
    if lock_hash is not None:
        require(before["validation_lock_epoch"] <= before["sealed_epoch"], "External evaluation preceded lock")
    require(manifest["ids"] == before["ids"], "External method changed question order")
    for file, key in (("records.jsonl", "records_sha256"), ("engine-trace.jsonl", "trace_sha256")):
        require(digest(path / file) == manifest[key], "Changed external output or trace")
    inputs = read_jsonl(path / "input/gsm8k/test.jsonl")
    require(digest(path / "input/gsm8k/test.jsonl") == manifest["input_sha256"], "Changed external input")
    require(inputs == [dict(problem=q["question"], answer="") for q in bank],
            "External generation received labels or changed text")
    records = read_jsonl(path / "records.jsonl")
    trace = read_jsonl(path / "engine-trace.jsonl")
    require([r["id"] for r in records] == before["ids"], "Missing or duplicated external answers")
    costs, warmup = summarize_tokens(trace, before["ids"])
    answers = final_answers(trace, before["ids"])
    require(warmup == manifest["warmup_generated_tokens"], "Unaccounted warmup")
    for request in trace:
        require(before["sealed_epoch"] <= request["start_epoch"] <= manifest["finished_epoch"],
                "External request outside sealed invocation")
        require(0 <= len(request["output_ids"]) <= request["max_tokens"], "Invalid external output length")
        require(request["finish_reason"] in ("length", "stop"), "Unfinished external request")
    for row, question in zip(records, bank, strict=True):
        require(row["question"] == question["question"] and row["repeat"] == repeat,
                "Changed question or external repeat")
        require(row["cost"] == costs[row["id"]], "Incomplete external token accounting")
        require(row["final_text"] == answers[row["id"]], "Scored text differs from final generation")
        require(isinstance(row["completed"], bool), "Missing completion status")
    return records, manifest


def values_for_repeats(repeats, bank, gold):
    require(len(repeats) == 2, "Missing external repetition")
    expected = [q["id"] for q in bank]
    for j, rows in enumerate(repeats):
        require([r["id"] for r in rows] == expected and all(r["repeat"] == j for r in rows),
                "Missing, repeated, or reordered external samples")
    observations = np.array([[[float(r["completed"] and
                                     grade_answer(r["final_text"], gold[r["id"]], "numeric_v2").correct),
                               r["cost"]["full_generated_tokens"]] for r in rows] for rows in repeats])
    return observations.mean(axis=0)  # One sampling unit is one question, not one repeat.


def choose_validation(means, accuracy_target, token_targets):
    eligible = [name for name, value in means.items() if value[0] >= accuracy_target - 1e-12]
    primary = (min(eligible, key=lambda n: (means[n][1], -means[n][0], n)) if eligible else
               min(means, key=lambda n: (-means[n][0], means[n][1], n)))
    hull = [list(point) for point in upper_hull([(value[1], value[0], name) for name, value in means.items()])]
    recipes = {str(target): mixture(hull, "tokens", target) for target in token_targets}
    needed = {primary}
    for recipe in recipes.values():
        if recipe is not None:
            needed.update(name for name, _ in recipe)
    return dict(primary=primary, accuracy_target=float(accuracy_target), target_met=bool(eligible),
                validation_means={n: list(map(float, v)) for n, v in means.items()},
                hull=hull, frozen_token_recipes=recipes, evaluation_menu=sorted(needed),
                rule="Validation minimum complete generated tokens at Fixed384 accuracy, else highest accuracy")


def audit_external_root(source):
    """Check the complete external study before an analyzer opens evaluation gold."""
    source = Path(source)
    validate_bank()
    config = registered()
    manifest = json.loads((source / "manifest.json").read_text())
    require(manifest["status"] == "complete" and manifest["fixture_only"] is False,
            "External study not complete")
    require(manifest["registration_sha256"] == digest(REGISTRATION), "Changed external protocol")
    require(digest(source / "validation-lock.json") == manifest["validation_lock_sha256"],
            "Changed external validation lock")
    lock = json.loads((source / "validation-lock.json").read_text())
    settings = menu(config)
    expected_lock = choose_validation(lock["validation_means"], lock["accuracy_target"], config["token_targets"])
    require(all(lock[k] == v for k, v in expected_lock.items()), "External selection was changed after validation")
    require(lock["sealed_epoch"] == manifest["validation_lock_epoch"], "Changed lock timestamp")
    roles = {}
    for role in ("validation", "evaluation"):
        bank = read_jsonl(BANK / (role + ".jsonl"))
        require(len(bank) == COUNTS[role], "Changed bank size")
        names = sorted(settings) if role == "validation" else lock["evaluation_menu"]
        roles[role] = {}
        for name in names:
            rows = []
            for repeat in range(REPEATS[role]):
                relative = f"{role}/{name}/repeat-{repeat}"
                require(relative in manifest["run_manifests"], "Missing external run manifest")
                require(digest(source / relative / "manifest.json") == manifest["run_manifests"][relative],
                        "Changed external run manifest")
                records, run = audit_case(source / relative, bank, settings[name], repeat,
                                         manifest["validation_lock_sha256"] if role == "evaluation" else None)
                require(run["backend"] == manifest["backend"], "External engine drift")
                if role == "validation":
                    require(run["finished_epoch"] <= lock["sealed_epoch"], "Validation was generated after selection")
                rows.append(records)
            roles[role][name] = rows
    expected = {f"{role}/{name}/repeat-{repeat}" for role, entries in roles.items()
                for name in entries for repeat in range(2)}
    require(set(manifest["run_manifests"]) == expected, "Undeclared or missing external measurements")
    return manifest, lock, roles
