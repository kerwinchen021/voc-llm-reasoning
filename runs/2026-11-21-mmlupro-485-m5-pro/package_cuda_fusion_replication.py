"""Bundle the verified fusion protocol with its registered development cohort."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from freeze_mmlupro_blind_fusion_replication import NAME
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from package_cuda_paired_development import python_sources
import portable_voc


def build(study, runtime):
    q, plan, sampling, fitted, binding = inputs(study, runtime / portable_voc.MODEL.parent)
    package_folder = study / "cuda-blind-fusion-transport"
    package_folder.mkdir(exist_ok=True)
    registration_file = study / NAME / "REGISTRATION.json"
    registration = read(registration_file)
    cohort = registration_file.parent / "cohort.jsonl"
    previous = study / "mmlupro-prompt-batch-independent-fresh"
    previous_seal = read(previous / "REGISTRATION.json")
    weight_name = previous_seal["candidate"]["weights"]
    weights = previous / weight_name
    weight_digest = previous_seal["artifacts"][weight_name]
    assert portable_voc.hash_file(weights) == weight_digest
    assert read(weights) == fitted
    assert portable_voc.hash_file(cohort) == registration["roster_sha256"]
    assert q.sha256 == registration["original"] == portable_voc.Q_SHA
    assert binding["plan"] == registration["registered_plan_sha256"]
    rule_digest = portable_voc.hash_file(registration_file)
    binding = dict(binding, fusion_registration=rule_digest, weights_sha256=weight_digest)
    seal = dict(binding=binding, plan={name:plan[name] for name in ("phase","locked_v60_arm")},
                sampling=asdict(sampling))
    files = python_sources(study, runtime, entry="mmlupro_fusion_replication_portable")
    files.update({
        "REGISTRATION.json": registration_file.read_bytes(),
        "cohort.jsonl": cohort.read_bytes(),
        "original70.json": portable_voc.source_path(plan["original"]["path"]).read_bytes(),
        "POLICY.json": (json.dumps(seal,indent=2)+"\n").encode(),
        "weights.json": weights.read_bytes(),
    })
    digests = {name:sha256(content).hexdigest() for name,content in files.items()}
    assert digests["original70.json"] == q.sha256
    assert digests["weights.json"] == weight_digest
    manifest = dict(sha256=digests, scope="96 author auxiliary_train development questions, two seeds, "
                    "Original70/native432/fusion112. This package excludes independent questions, old raw "
                    "traces and weights for the author model. Use the pinned model snapshot after shared "
                    "GPU lease and CUDA preflight.", model=portable_voc.REPO, revision=portable_voc.REVISION)
    files["ARTIFACTS.json"] = (json.dumps(manifest,indent=2)+"\n").encode()
    path = package_folder / "panfeng-cuda-fusion-replication.zip"
    stage = path.with_suffix(".next")
    with ZipFile(stage,"w",compression=ZIP_DEFLATED) as archive:
        for name,content in sorted(files.items()):
            archive.writestr(name,content)
    with ZipFile(stage) as archive:
        assert set(archive.namelist()) == set(files) and archive.testzip() is None
        assert all(sha256(archive.read(name)).hexdigest() == digest for name,digest in digests.items())
    stage.replace(path)
    print(path, len(files), portable_voc.hash_file(path), path.stat().st_size)


if __name__ == "__main__":
    build(*(Path(value).resolve() for value in sys.argv[1:]))
