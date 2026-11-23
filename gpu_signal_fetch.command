#!/bin/zsh
# Copy results back, release the lease. Stop the instance in the Vast console afterwards (disk kept).
cd "$(dirname "$0")" || exit 1
KEY=~/.ssh/panfeng_ra3_ed25519; H=${PANFENG_SSH:--p 42093 root@74.82.223.25}
DEST=runs/2026-11-21-mmlupro-485-m5-pro/signal-acquisition/results; mkdir -p "$DEST"
ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes ${=H} 'cd /workspace/voc/signal-acquisition && tar czf - out smoke full.log 2>/dev/null' | tar xzf - -C "$DEST" && echo fetched
python3 -c "import json;m=json.load(open('$DEST/out/manifest.json'));print(m['status'],m['done'],'/',m['target'])" && \
 ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes ${=H} 'grep -q "\"complete\"" /workspace/voc/signal-acquisition/out/manifest.json && rm -f /workspace/voc/LEASE-signal-acquisition.json && echo lease released'
read "?回车关闭"
