"""Package a pushed source commit, selected price and frozen study inputs."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


def build(archive,manifest,paths=None):
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/panfeng-jiang'],text=True).split()[0]
    if head!=remote:raise ValueError('Source must be pushed before GPU execution')
    paths=paths if paths is not None else ['pyproject.toml','voc_controller','voc_baseline','scripts','configs','examples/cohorts',
        'artifacts/budget-large-20261109/run/controller.json','artifacts/full-budget-selection-20261109/controller.json',
        'artifacts/batch-voc-20261110/old-training-items.json','artifacts/global-gpu-study-20261110']
    raw=subprocess.check_output(['git','archive','--format=tar',head,*paths]);hashes={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as incoming,tarfile.open(archive,'w:gz') as out:
        for member in incoming:
            if member.isdir():out.addfile(member);continue
            if not member.isfile():raise ValueError('Unexpected source archive member')
            data=incoming.extractfile(member).read();hashes[member.name]=hashlib.sha256(data).hexdigest();out.addfile(member,io.BytesIO(data))
        data=(head+'\n').encode();member=tarfile.TarInfo('SOURCE_COMMIT');member.size=len(data);out.addfile(member,io.BytesIO(data))
    record={'source_commit':head,'archive_sha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        'archive_bytes':Path(archive).stat().st_size,'file_sha256':hashes,'built_at_utc':datetime.now(timezone.utc).isoformat()}
    Path(manifest).write_text(json.dumps(record,indent=2)+'\n');return record
