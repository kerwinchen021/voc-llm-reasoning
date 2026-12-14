"""Run registered DEER validation and sealed evaluation on the existing CUDA engine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from scripts.audit_compare_study import digest, require
from scripts.deer_upstream import run_deer
from scripts.external_controls import REGISTRATION, registered, menu, seal, audit_case, values_for_repeats, choose_validation
from scripts.repeated_pilot_design import BANK, validate_bank
from scripts.repeated_pilot_model import arrays
from scripts.run_repeated_pilot import check_deadline
from voc_baseline.config import ModelConfig, SamplingConfig
from voc_controller.pipeline import read_jsonl, write_json


def run(pilot, output, deadline):
    from voc_baseline.vllm_backend import VLLMBackend
    pilot, output = Path(pilot), Path(output)
    cfg = validate_bank()
    external = registered()
    settings = menu(external)
    previous = json.loads((pilot / "manifest.json").read_text())
    require(previous["fixture_only"] is False and previous["status"] == "complete", "Pilot must complete first")
    require(previous["registered_sha256"] == digest(BANK / "manifest.json"), "Pilot protocol changed")
    require(digest(pilot / "validation.jsonl") == previous["validation_sha256"], "Pilot validation changed")
    check_deadline(deadline)
    output.mkdir(parents=True, exist_ok=False)
    source_commit = Path("SOURCE_COMMIT").read_text().strip()
    manifest = dict(status="initializing", fixture_only=False, source_commit=source_commit,
                    registration_sha256=digest(REGISTRATION), pilot_manifest_sha256=digest(pilot / "manifest.json"),
                    pilot_validation_sha256=previous["validation_sha256"], started_epoch=time.time(),
                    deadline_epoch=deadline, run_manifests={})
    write_json(output / "manifest.json", manifest)
    start = time.perf_counter()
    try:
        backend = VLLMBackend(ModelConfig(id=cfg["model"], revision=cfg["revision"], device="cuda",
                                         dtype="float16", local_files_only=True), SamplingConfig(**cfg["sampling"]))
        actual = backend.engine.llm_engine.vllm_config
        require(actual.model_config.enforce_eager and not actual.cache_config.enable_prefix_caching
                and str(actual.compilation_config.cudagraph_mode) == "NONE", "Unmatched external engine settings")
        require(backend.metadata == previous["backend"] and not backend.fixture_only, "Pilot and external engine differ")
        manifest.update(status="running", backend=backend.metadata)
        write_json(output / "manifest.json", manifest)
        validation = read_jsonl(BANK / "validation.jsonl")
        gold = {q["id"]: q["answer"] for q in validation}
        pilot_rows = read_jsonl(pilot / "validation.jsonl")
        require([r["id"] for r in pilot_rows] == [q["id"] for q in validation], "Changed pilot validation roster")
        correct, _ = arrays(pilot_rows, gold)
        accuracy_target = float(correct[:, :, 2].mean())

        def measure(role, name, repeat, bank, lock=None):
            check_deadline(deadline)
            setting = settings[name]
            relative = f"{role}/{name}/repeat-{repeat}"
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            lock_hash = digest(output / "validation-lock.json") if lock is not None else None
            if lock is not None:
                require(lock_hash == manifest["validation_lock_sha256"], "Changed lock before external evaluation")
            seal(path.with_suffix(".seal.json"), dict(role=role, setting=setting, repeat=repeat,
                 ids=[q["id"] for q in bank], registration_sha256=digest(REGISTRATION),
                 validation_lock_sha256=lock_hash, validation_lock_epoch=lock["sealed_epoch"] if lock else None,
                 sealed_epoch=time.time()))
            run_deer(backend, bank, path, repeat=repeat, deadline=deadline, **setting)
            records, _ = audit_case(path, bank, setting, repeat, lock_hash)
            manifest["run_manifests"][relative] = digest(path / "manifest.json")
            write_json(output / "manifest.json", manifest)
            print(json.dumps(dict(role=role, configuration=name, repeat=repeat, completed_runs=len(manifest["run_manifests"]))), flush=True)
            return records

        means = {}
        for name in sorted(settings):
            repeats = [measure("validation", name, r, validation) for r in range(external["repeats"])]
            means[name] = values_for_repeats(repeats, validation, gold).mean(axis=0)
        lock = choose_validation(means, accuracy_target, external["token_targets"])
        lock.update(sealed_epoch=time.time(), registration_sha256=digest(REGISTRATION),
                    pilot_validation_sha256=previous["validation_sha256"])
        seal(output / "validation-lock.json", lock)
        manifest.update(validation_lock_sha256=digest(output / "validation-lock.json"),
                        validation_lock_epoch=lock["sealed_epoch"])
        write_json(output / "manifest.json", manifest)
        evaluation = read_jsonl(BANK / "evaluation.jsonl")
        require(all(set(q) == {"id", "question"} for q in evaluation), "Evaluation gold must not reach GPU")
        for name in lock["evaluation_menu"]:
            for repeat in range(external["repeats"]):
                measure("evaluation", name, repeat, evaluation, lock)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(wall_s=time.perf_counter()-start, finished_epoch=time.time())
        write_json(output / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    args = parser.parse_args()
    run(args.pilot, args.output, args.deadline_epoch)
