"""Build a small transport package for the fixed-weight CUDA preflight."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile


ROOT_FILES = ("torch_voc_backend.py","torch_voc_backend_smoke.py","torch_numeric_readout.py")
VOC_FILES = ("__init__.py","config.py","inference.py","grading.py","grading_v2.py")
RUN = r"""#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
VOC_DEVICE="\${VOC_DEVICE:-cuda}"
VOC_PYTHON="\${VOC_PYTHON:-python3}"
"$VOC_PYTHON" - <<'PY'
import json
from hashlib import sha256
from pathlib import Path
d = json.loads(Path("ARTIFACTS.json").read_bytes())
assert all(sha256(Path(name).read_bytes()).hexdigest() == digest for name,digest in d["sha256"].items())
PY
"$VOC_PYTHON" torch_voc_backend_smoke.py --device "$VOC_DEVICE" --tokenizer-model "$1" --output DECODE_SMOKE.json
"$VOC_PYTHON" torch_numeric_readout.py --device "$VOC_DEVICE" --model "$1" --fixtures FIXTURES.json --output NUMERIC_AUDIT.json
"""


def box_source(src):
    source = src/"stochastic_voc"/"short_path.py"
    text = source.read_text()
    items = ast.parse(text).body
    head = next(node for node in items if isinstance(node,ast.Assign)
                and [target.id for target in node.targets if isinstance(target,ast.Name)]==["BOX_HEAD"])
    box = next(node for node in items if isinstance(node,ast.FunctionDef) and node.name=="complete_box")
    validator_source = src/"stochastic_voc"/"verify_distill_online.py"
    validator_text = validator_source.read_text()
    valid = next(node for node in ast.parse(validator_text).body
                 if isinstance(node,ast.FunctionDef) and node.name=="valid")
    reduced = ("import re\nfrom voc_baseline.grading import grade_answer\n\n"+
               ast.get_source_segment(text,head)+"\n\n"+ast.get_source_segment(validator_text,valid)+"\n\n"+
               ast.get_source_segment(text,box)+"\n")
    return reduced.encode(), {str(path.relative_to(src)):sha256(path.read_bytes()).hexdigest()
                               for path in (source,validator_source)}


def run(study,runtime):
    folder = study / "cuda-numeric-readout-preflight"
    box, provenance = box_source(runtime)
    parts = {"stochastic_voc/short_path.py": box,
             "FIXTURES.json": (folder/"FIXTURES.json").read_bytes(),
             "run.sh": RUN.replace("\\$","$").encode()}
    parts.update({name:(study/name).read_bytes() for name in ROOT_FILES})
    parts.update({"voc_baseline/"+name:(runtime/"voc_baseline"/name).read_bytes() for name in VOC_FILES})
    digests = {name:sha256(payload).hexdigest() for name,payload in parts.items()}
    fixture = json.loads(parts["FIXTURES.json"])
    report = dict(sha256=digests,upstream_sha256=provenance,model=fixture["model"],
                  revision=fixture["revision"],weight_sha256=fixture["weight_sha256"],
                  purpose="Verify CUDA generation stop and cache logic with a tiny model, then score "
                          "16 archived development readout requests on the pinned full checkpoint. "
                          "Use an existing CUDA environment and a local author snapshot. Invoke "
                          "sh run.sh /path/to/pinned/snapshot after obtaining the shared lease.")
    parts["ARTIFACTS.json"] = (json.dumps(report,indent=2)+"\n").encode()
    path = folder/"panfeng-cuda-preflight.zip"
    tmp = path.with_suffix(".next")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED) as archive:
        for name,payload in sorted(parts.items()):
            archive.writestr(name,payload)
    with ZipFile(tmp) as archive:
        assert archive.testzip() is None and set(archive.namelist()) == set(parts)
        assert all(sha256(archive.read(name)).hexdigest()==digest for name,digest in digests.items())
    tmp.replace(path)
    print(path,sha256(path.read_bytes()).hexdigest(),path.stat().st_size)


if __name__ == "__main__":
    run(*(Path(value).resolve() for value in sys.argv[1:]))
