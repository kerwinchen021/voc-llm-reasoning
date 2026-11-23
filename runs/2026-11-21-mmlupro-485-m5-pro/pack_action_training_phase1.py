"""Bundle the frozen cohort and hash-verified portable action dependencies."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED


def run(root):
    study=root/"mmlu-next-action-training";base=root/"cuda-blind-fusion-transport"/"panfeng-cuda-fusion-replication.zip"
    h=lambda b:sha256(b).hexdigest()
    assert h(base.read_bytes())=="e6745ac5dbc75549697d495e791c8bc252e75d2aa4441be135350abb81ee8942"
    with ZipFile(base) as z:
        assert all(h(z.read(n))==d for n,d in json.loads(z.read("ARTIFACTS.json"))["sha256"].items())
        files={"base/"+n:z.read(n) for n in z.namelist()}
    for name in ("AUDIT.json","cohort.jsonl"):files["study/"+name]=(study/name).read_bytes()
    smoke=(root/"arc-author-train-numeric-development"/"cohort-ARC-Challenge.jsonl").read_bytes().splitlines()[0]
    files["study/old-smoke.jsonl"]=smoke+b"\n"
    for name in ("arc_short_vote_development.py","arc_option_visibility.py","run_action_training_phase1.py"):
        files[name]=(root/name).read_bytes()
    files["run.sh"]=b'''#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
export PYTHONPATH="$PWD/base"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_action_training_phase1.py "$1" "$2"
'''
    files["SHA256SUMS"]="".join(h(b)+"  "+n+"\n" for n,b in sorted(files.items())).encode()
    dest=study/"panfeng-action-training-phase1.zip";tmp=dest.with_suffix(".next")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as z:
        for n,b in sorted(files.items()):z.writestr(n,b)
    with ZipFile(tmp) as z:assert z.testzip() is None and all(z.read(n)==b for n,b in files.items())
    tmp.replace(dest);print(dest.name,h(dest.read_bytes()),len(files))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
