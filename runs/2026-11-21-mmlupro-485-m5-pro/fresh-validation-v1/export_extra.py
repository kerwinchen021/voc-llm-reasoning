"""Read-only: collect every question/problem text found in the VoC runtime's json/jsonl/parquet-free files
(research/, artifacts/, outputs/), to widen the exposure registry (ASDiv, AllArith, SVAMP, GSM8K ... any source)."""
import json, sys
from pathlib import Path
RUNTIME = Path.home()/"Library/Application Support/VoC Runtime/project"
OUT = Path(sys.argv[1]).resolve()/"fresh-validation-v1"/"sources"/"extra_texts.jsonl"
KEYS = {"question", "problem", "prompt", "Body", "body", "Question", "input", "text"}
seen = set(); n_files = 0
def walk(v, out):
    if isinstance(v, dict):
        for k, x in v.items():
            if k in KEYS and isinstance(x, str) and 30 <= len(x) <= 20000: out.add(x)
            else: walk(x, out)
    elif isinstance(v, list):
        for x in v: walk(x, out)
with OUT.open("w") as f:
    for root in ("research", "artifacts", "outputs", "data"):
        base = RUNTIME/root
        if not base.exists(): continue
        for p in base.rglob("*"):
            if p.suffix not in (".json", ".jsonl") or not p.is_file() or p.stat().st_size > 300_000_000: continue
            n_files += 1; texts = set()
            try:
                if p.suffix == ".jsonl":
                    for line in p.open(errors="ignore"):
                        try: walk(json.loads(line), texts)
                        except Exception: pass
                else: walk(json.loads(p.read_text(errors="ignore")), texts)
            except Exception: continue
            for t in texts:
                h = hash(t)
                if h in seen: continue
                seen.add(h); f.write(json.dumps({"file": str(p.relative_to(RUNTIME)), "text": t}) + "\n")
print("files", n_files, "unique texts", len(seen))
