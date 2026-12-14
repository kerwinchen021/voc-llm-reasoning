"""Verify and run the frozen MMLU blind-fusion CUDA development transport."""

import argparse
import json
from pathlib import Path

from run_blind_fusion_replication import run
from stochastic_voc.adapter import FrozenQAdapter
from voc_baseline.config import SamplingConfig
import portable_voc


def read(path):
    return json.loads(path.read_bytes())


def load_package(root, model):
    manifest_file = root / "ARTIFACTS.json"
    manifest = read(manifest_file)
    for name, digest in manifest["sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or portable_voc.hash_file(path) != digest:
            raise ValueError(f"Package artifact hash mismatch: {name}")
    policy = read(root / "POLICY.json")
    binding = policy["binding"]
    for name, digest in binding["files"].items():
        path = model / name
        if portable_voc.hash_file(path) != digest:
            raise ValueError(f"Pinned model artifact hash mismatch: {name}")
    registration = root / "REGISTRATION.json"
    seal = read(registration)
    cohort = root / "cohort.jsonl"
    assert binding["plan"] == seal["registered_plan_sha256"]
    assert binding["files"]["model.safetensors"] == seal["model"] == portable_voc.MODEL_SHA
    assert manifest["sha256"][cohort.name] == seal["roster_sha256"]
    assert manifest["sha256"][registration.name] == binding["fusion_registration"]
    assert manifest["sha256"]["weights.json"] == binding["weights_sha256"]
    q = FrozenQAdapter(root / "original70.json", expected_sha256=binding["original_q"])
    assert q.sha256 == seal["original"] == portable_voc.Q_SHA
    rows = [json.loads(line) for line in cohort.read_text().splitlines()]
    assert len(rows) == len({row["id"] for row in rows}) == 96
    assert {row["source_split"] for row in rows} == {"auxiliary_train"}
    assert [row["id"] for row in rows] == sum(seal["plan"]["groups"], [])
    binding = dict(binding, package_sha256=portable_voc.hash_file(manifest_file))
    prepared = q, policy["plan"], SamplingConfig(**policy["sampling"]), read(root / "weights.json"), binding
    return prepared, registration, cohort, len(manifest["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=lambda value:Path(value).resolve())
    parser.add_argument("output", type=lambda value:Path(value).resolve())
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--groups", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.groups is not None and args.groups<1:
        parser.error("--groups must be positive")
    root = Path(__file__).resolve().parent
    prepared, registration, cohort, count = load_package(root, args.model)
    if args.check_only:
        print(f"Verified {count} package artifacts, the pinned model and all 96 registered development questions.")
        return
    run(args, prepared, registration, cohort, args.output)


if __name__ == "__main__":
    main()
