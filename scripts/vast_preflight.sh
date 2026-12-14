#!/usr/bin/env bash
# Read-only preflight to run INSIDE the user's existing Vast.ai instance.
# Does not start training, install packages, change keys, or stop/destroy resources.
set -euo pipefail
date -u '+%Y-%m-%dT%H:%M:%SZ'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
else
  printf '%s\n' 'No nvidia-smi found; GPU readiness is unverified.'
fi
df -h .
python3 - <<'PY'
import importlib.metadata as m
import json, platform, shutil
packages={}
for name in ('torch','vllm','transformers','numpy','scikit-learn','huggingface-hub'):
    try: packages[name]=m.version(name)
    except m.PackageNotFoundError: packages[name]=None
print(json.dumps({'python':platform.python_version(),'packages':packages,
                  'git_available':shutil.which('git') is not None},indent=2))
PY
