"""Bundle the frozen paired study and already-verified torch transport."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED


def run(root):
    study=root/"mmlu-author-unused-direct-fallback"
    base=root/"cuda-blind-fusion-transport"/"panfeng-cuda-fusion-replication.zip"
    h=lambda b:sha256(b).hexdigest()
    assert h(base.read_bytes())=="e6745ac5dbc75549697d495e791c8bc252e75d2aa4441be135350abb81ee8942"
    with ZipFile(base) as archive:
        assert archive.testzip() is None
        sealed=json.loads(archive.read("ARTIFACTS.json"))
        assert all(h(archive.read(n))==v for n,v in sealed["sha256"].items())
        files={"base/"+n:archive.read(n) for n in archive.namelist()}
    for name in ("REGISTRATION.json","cohort.jsonl"):
        files["study/"+name]=(study/name).read_bytes()
    for name in ("direct_box_fallback_live.py","run_direct_box_development.py"):
        files[name]=(root/name).read_bytes()
    files["run.sh"]=b"""#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
model="$(realpath "$1")"
output="$(realpath -m "$2")"
export PYTHONPATH="$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_direct_box_development.py "$PWD/study" "$model" "$output" --package "$PWD/base" --device cuda
"""
    files["SHA256SUMS"]="".join(h(b)+"  "+n+"\n" for n,b in sorted(files.items())).encode()
    out=study/"panfeng-direct-fallback-development.zip"
    stage=out.with_suffix(".next")
    with ZipFile(stage,"w",compression=ZIP_DEFLATED) as z:
        for n,b in sorted(files.items()):z.writestr(n,b)
    with ZipFile(stage) as z:assert z.testzip() is None and all(z.read(n)==b for n,b in files.items())
    stage.replace(out)
    print(out.name,h(out.read_bytes()),len(files))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
