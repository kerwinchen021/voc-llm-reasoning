#!/bin/zsh
cd "$(dirname "$0")" || exit 1
KEY=~/.ssh/panfeng_ra3_ed25519; H=${PANFENG_SSH:--p 42093 root@74.82.223.25}
OUT=runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/status.log
ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 ${=H} 'R=/workspace/voc/signal-acquisition
date -Is; nvidia-smi -i 1 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
tail -3 $R/full.log 2>/dev/null; python3 -c "import json;m=json.load(open(\"$R/out/manifest.json\"));print(m[\"status\"],m[\"done\"],\"/\",m[\"target\"],\"signals\",m.get(\"signal_segments\"))" 2>/dev/null; df -h /workspace | tail -1' 2>&1 | tee "$OUT"
read "?回车关闭"
