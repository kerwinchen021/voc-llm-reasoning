#!/usr/bin/env bash
set -euo pipefail
env_root=/opt/voc-pilot/.venv-vllm0112
export PATH="$env_root/bin:$PATH"
export VLLM_NO_USAGE_STATS=1
export HF_HUB_DISABLE_TELEMETRY=1
python3 - <<'PY'
import shutil
assert shutil.disk_usage('/opt/voc-pilot').free > 25*1024**3, 'Insufficient space for isolated fast environment'
PY
[[ -x "$env_root/bin/python" ]] || python3 -m venv "$env_root"
export PIP_CACHE_DIR=/opt/voc-pilot/.cache/pip-vllm
"$env_root/bin/python" -m pip install 'pip<27' 'setuptools>=68'
"$env_root/bin/python" -m pip install 'vllm==0.11.2' 'transformers==4.57.6' 'jinja2>=3.1,<4' 'numpy>=1.24,<3' 'ninja>=1.11,<2'
command -v ninja
"$env_root/bin/python" -m scripts.probe_fast_backend
