"""Run the sealed 96-question Torch development transport package."""

import argparse
import json
from pathlib import Path

from mmlupro_torch_paired_development import run
from mmlupro_v60_submitted_audit import read
from stochastic_voc.adapter import FrozenQAdapter
from voc_baseline.config import SamplingConfig
import portable_voc


def launch(args):
    root = Path(__file__).resolve().parent
    manifest_file = root / "ARTIFACTS.json"
    manifest = read(manifest_file)
    for name, digest in manifest["sha256"].items():
        file = (root / name).resolve()
        assert file.is_relative_to(root) and portable_voc.hash_file(file) == digest
    seal = read(root / "POLICY.json")
    binding = seal["binding"]
    for name, digest in binding["files"].items():
        if portable_voc.hash_file(args.model / name) != digest:
            raise ValueError(f"Unexpected fixed model file: {name}")
    q = FrozenQAdapter(root / "original70.json", expected_sha256=binding["original_q"])
    cohort = [row for row in map(json.loads, (root / "cohort.jsonl").read_text().splitlines())]
    assert len(cohort) == len({row["id"] for row in cohort}) == 96
    assert {row["source_split"] for row in cohort} <= {"dev", "validation"}
    if args.smoke:
        cohort = [row for row in cohort if row["id"] in seal["smoke_ids"]]
        assert len(cohort) == 2
    if args.check_only:
        print(f"Verified {len(manifest['sha256'])} package files, {len(cohort)} selected questions and all fixed model files.")
        return
    binding = dict(binding, package_sha256=portable_voc.hash_file(manifest_file))
    prepared = q, seal["plan"], SamplingConfig(**seal["sampling"]), read(root / "weights.json"), binding
    run(args, prepared, cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=lambda value: Path(value).resolve())
    parser.add_argument("output", type=lambda value: Path(value).resolve())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    launch(parser.parse_args())
