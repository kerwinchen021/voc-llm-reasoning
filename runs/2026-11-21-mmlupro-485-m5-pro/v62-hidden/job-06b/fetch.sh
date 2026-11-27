#!/bin/zsh
# Copy outputs and logs back to the project (results/), then verify the manifest receipts.
R=/workspace/voc/v62-collect-06b
DEST=../results-06b; mkdir -p "$DEST"
${=SSH} "cd $R && tar czf - out smoke smoke.log full.log 2>/dev/null" | tar xzf - -C "$DEST" || exit 1
python3 - "$DEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
d = Path(sys.argv[1]) / "out"
m = json.loads((d / "manifest.json").read_text())
bad = [k for k, h in m["receipts"].items() if hashlib.sha256((d / "batches" / k).read_bytes()).hexdigest() != h]
print(m["status"], m["done"], "/", m["target"], "receipt mismatches:", len(bad))
sys.exit(1 if bad else 0)
PY
