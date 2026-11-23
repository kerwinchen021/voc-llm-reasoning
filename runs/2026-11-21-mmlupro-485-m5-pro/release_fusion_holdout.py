"""Bind the prospective holdout to a fully reconciled CUDA development configuration."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from mmlupro_v60_submitted_audit import read
import portable_voc


def release(protocol_dir, package, development, output):
    protocol_file = protocol_dir/"PROTOCOL.json"
    protocol = read(protocol_file)
    audit = read(development)
    if not (audit["complete"] and audit["device"] == "cuda" and audit["all_seed_gate_pass"]):
        raise ValueError("The proposed rule still needs its full paired CUDA development result.")
    status_file = development.with_name("manifest.json")
    status = read(status_file)
    assert audit["manifest_sha256"] == portable_voc.hash_file(status_file)
    assert audit["receipts"] == status["receipts"] and status["status"] == "complete"
    assert audit["seeds_with_bill_mismatch"] == 0
    assert set(audit["by_seed"]) == {str(seed) for seed in protocol["seeds"]}
    with ZipFile(package) as archive:
        assert archive.testzip() is None
        manifest_data = archive.read("ARTIFACTS.json")
        registration_data = archive.read("REGISTRATION.json")
        manifest, candidate = json.loads(manifest_data),json.loads(registration_data)
        assert all(sha256(archive.read(name)).hexdigest() == digest for name,digest in manifest["sha256"].items())
    manifest_hash, candidate_hash = (sha256(data).hexdigest() for data in (manifest_data,registration_data))
    expected = status["binding"]
    assert expected["source_registration"] == audit["registration_sha256"] == candidate_hash
    assert expected["package_sha256"] == manifest_hash
    assert protocol["model"] == candidate["model"] and protocol["q"] == candidate["original"]
    files = {name:Path(__file__).resolve().with_name(name).read_bytes()
             for name in ("acquire_fusion_holdout.py","mmlupro_fusion_holdout_protocol.py")}
    for panel in protocol["panels"].values():
        path = protocol_dir/panel["file"]
        assert portable_voc.hash_file(path) == panel["prompts_sha256"]
        files[path.name] = path.read_bytes()
    files["PROTOCOL.json"] = protocol_file.read_bytes()
    sealed = dict(protocol_sha256=portable_voc.hash_file(protocol_file),
                  candidate_registration_sha256=candidate_hash,package_manifest_sha256=manifest_hash,
                  package_zip_sha256=portable_voc.hash_file(package),
                  worker_sha256=sha256(files["acquire_fusion_holdout.py"]).hexdigest(),
                  protocol_code_sha256=sha256(files["mmlupro_fusion_holdout_protocol.py"]).hexdigest(),
                  verified_development_sha256=portable_voc.hash_file(development))
    files["RELEASE.json"] = (json.dumps(sealed,indent=2)+"\n").encode()
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = output.with_suffix(".next")
    with ZipFile(stage,"w") as archive:
        for name,data in sorted(files.items()):
            archive.writestr(name,data)
    with ZipFile(stage) as archive:
        assert archive.testzip() is None and all(archive.read(name)==data for name,data in files.items())
    stage.replace(output)
    print(json.dumps({"sha256":portable_voc.hash_file(output),"files":len(files)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol_dir","package","development","output"):
        parser.add_argument(name,type=lambda name:Path(name).resolve())
    release(**vars(parser.parse_args()))
