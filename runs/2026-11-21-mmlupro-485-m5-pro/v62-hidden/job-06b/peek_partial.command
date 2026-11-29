#!/bin/zsh
# Read-only: copy the batches finished so far by the running v62 0.6B job into ../results-06b-partial (no remote changes).
cd "$(dirname "$0")"
python3 - <<'PY' > peek.log 2>&1
import sys, subprocess, shlex
sys.path.insert(0, "/Users/gavin0576/Documents/ChatGPT/New project/research-station")
import panfeng_scheduler as S
t = S.connect(); print("target", t)
ssh = " ".join(shlex.quote(x) for x in S.ssh_prefix(*t))
cmd = f"mkdir -p ../results-06b-partial && {ssh} 'cd /workspace/voc/v62-collect-06b && tar czf - out/batches out/hidden smoke.log 2>/dev/null' | tar xzf - -C ../results-06b-partial"
print(subprocess.run(cmd, shell=True, capture_output=True, text=True))
PY
echo done >> peek.log

