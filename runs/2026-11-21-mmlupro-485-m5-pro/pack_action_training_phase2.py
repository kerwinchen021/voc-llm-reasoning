"""Create a deterministic add-on for the already registered first-phase package."""
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json


def run(root):
    dest=root/"mmlu-next-action-training"
    phase1=dest/"panfeng-action-training-phase1.zip"
    h=lambda b:sha256(b).hexdigest()
    assert h(phase1.read_bytes())=="69d673b28bb455646db2aa025b4d8e8bd49a0a042bb11a5357cb254750657d36"
    files={n:(root/n).read_bytes() for n in ("run_action_training_phase2.py","run_short_draft_repair.py","probe_prompt_option_margin.py")}
    assert h(files["run_short_draft_repair.py"])==json.loads((root/"first-short-repair-development/REGISTRATION.json").read_text())["runner"]
    files["phase2.sh"]=b'''#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum --quiet --check SHA256SUMS
sha256sum --quiet --check PHASE2_SHA256SUMS
export PYTHONPATH="$PWD/base"
export HF_HUB_OFFLINE=1
: "${CUDA_VISIBLE_DEVICES:?Set this to the single leased device}"
exec "${VOC_PYTHON:-/venv/main/bin/python}" run_action_training_phase2.py "$PWD" "$1" "$2" "$3"
'''
    files["PHASE2_SHA256SUMS"]="".join(h(b)+"  "+n+"\n" for n,b in sorted(files.items())).encode()
    with ZipFile(phase1) as z:assert set(files).isdisjoint(z.namelist())
    target=dest/"panfeng-action-training-phase2-addon.zip";temp=target.with_suffix(".next")
    with ZipFile(temp,"w") as out:
        for n,b in sorted(files.items()):out.writestr(ZipInfo(n,(2026,11,22,0,0,0)),b,compress_type=ZIP_DEFLATED)
    with ZipFile(temp) as z:assert z.testzip() is None and all(z.read(n)==b for n,b in files.items())
    temp.replace(target);print(h(target.read_bytes()),len(files))


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
