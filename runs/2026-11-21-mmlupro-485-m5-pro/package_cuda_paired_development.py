"""Build the sealed CUDA development package without independent cohorts or raw traces."""

import ast
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from mmlupro_torch_paired_development import inputs, roster
from mmlupro_v60_submitted_audit import read
import portable_voc


def python_sources(study, runtime, entry="mmlupro_torch_paired_portable"):
    pending = [entry]
    examined = set()
    payloads = {}
    while pending:
        name = pending.pop()
        if name in examined:
            continue
        examined.add(name)
        if "." in name:
            pending.append(name.rsplit(".", 1)[0])
        relative = name.replace(".", "/")
        candidates = (f"{relative}.py", f"{relative}/__init__.py")
        located = next(((folder / file, file) for folder in (study, runtime)
                        for file in candidates if (folder / file).is_file()), None)
        if located is None:
            continue
        path, file = located
        payloads[file] = path.read_bytes()
        package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
        for node in ast.walk(ast.parse(payloads[file])):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else []
                parent = ".".join(base + ([node.module] if node.module else []))
                if parent:
                    pending.append(parent)
                    pending.extend(f"{parent}.{item.name}" for item in node.names if item.name != "*")
    return payloads


def build(study, runtime):
    snapshot = runtime / portable_voc.MODEL.parent
    q, plan, sampling, _, binding = inputs(study, snapshot)
    assert q.sha256 == portable_voc.Q_SHA
    full = roster(study, True)
    small = roster(study, False)
    seal = dict(binding=binding, plan={name: plan[name] for name in ("phase", "locked_v60_arm")},
                sampling=asdict(sampling), smoke_ids=[row["id"] for row in small])
    source = study / "mmlupro-prompt-batch-independent-fresh"
    candidate = read(source / "REGISTRATION.json")
    weights = source / candidate["candidate"]["weights"]
    primary = study / "mmlu-author-dev-cap432-live"
    cohort = primary / "cohort.jsonl"
    assert len(full) == 96 and {row["source_split"] for row in full} <= {"dev", "validation"}
    payloads = python_sources(study, runtime)
    payloads.update({
        "cohort.jsonl": cohort.read_bytes(),
        "original70.json": portable_voc.source_path(plan["original"]["path"]).read_bytes(),
        "POLICY.json": (json.dumps(seal, indent=2) + "\n").encode(),
        "weights.json": weights.read_bytes(),
    })
    digests = {name: sha256(data).hexdigest() for name, data in payloads.items()}
    assert digests["weights.json"] == candidate["artifacts"][candidate["candidate"]["weights"]]
    assert digests["original70.json"] == portable_voc.Q_SHA
    assert digests["cohort.jsonl"] == read(primary / "AUDIT.json")["binding"]["roster_sha256"]
    manifest = dict(sha256=digests, scope="Exposed author development, 96 questions and two fixed seeds. "
                    "Run after CUDA preflight and a shared lease. Requires the pinned local author "
                    "model snapshot and the existing Torch/Transformers/Numpy/Scipy/scikit-learn environment.",
                    model=portable_voc.REPO, revision=portable_voc.REVISION)
    payloads["ARTIFACTS.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    folder = study / "cuda-paired-development-transport"
    folder.mkdir(exist_ok=True)
    path = folder / "panfeng-cuda-paired-development.zip"
    staging = path.with_suffix(".next")
    with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(payloads.items()):
            archive.writestr(name, data)
    with ZipFile(staging) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(payloads)
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in digests.items())
    staging.replace(path)
    print(path, len(payloads), portable_voc.hash_file(path), path.stat().st_size)


if __name__ == "__main__":
    build(*(Path(value).resolve() for value in sys.argv[1:]))
