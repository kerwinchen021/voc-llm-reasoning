"""Run on the Mac (via the .command). Read-only on the VoC runtime: copies pinned free-response
sources and dumps the trigram sets of every previously used prompt, for exposure screening.
No model is run and no answers are read."""
import hashlib, json, shutil, sys
from pathlib import Path
RUNTIME = Path.home()/"Library/Application Support/VoC Runtime/project"
PROJECT_RUNS = Path(sys.argv[1]).resolve()
OUT = PROJECT_RUNS/"fresh-validation-v1"/"sources"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUNTIME)); sys.path.insert(0, str(PROJECT_RUNS))
import os; os.chdir(RUNTIME)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
log = {"runtime": str(RUNTIME), "copied": {}, "pinned_dirs": {}}
outputs = RUNTIME/"outputs"
for d in sorted(outputs.glob("pinned-*")):
    log["pinned_dirs"][d.name] = sorted(f.name for f in d.iterdir())[:50]
for d in sorted(outputs.glob("pinned-*")):
    if any(k in d.name.lower() for k in ("tabmwp", "svamp", "asdiv")):
        for f in d.iterdir():
            if f.is_file() and f.stat().st_size < 200_000_000:
                dst = OUT/d.name/f.name; dst.parent.mkdir(exist_ok=True); shutil.copy2(f, dst)
                log["copied"][f"{d.name}/{f.name}"] = sha(dst)
from reserve_fresh_numeric_panels import previous_prompts, CHOICES, SOURCE
previous, known, receipts = previous_prompts(PROJECT_RUNS)
for directory in (SOURCE.ROOT.parent, PROJECT_RUNS):
    for file in directory.rglob("cohort*.jsonl"):
        for row in map(json.loads, file.read_text().splitlines()):
            if "id" in row and "question" in row:
                known.add(row["id"]); previous[row["id"]] = SOURCE.overlap.trigrams(row["question"].rsplit(CHOICES,1)[0])
dump = {k: sorted(map(list, v)) if v and not isinstance(next(iter(v)), str) else sorted(v) for k, v in previous.items()}
p = OUT/"previous_prompt_trigrams.json"; p.write_text(json.dumps(dump))
(OUT/"known_ids.json").write_text(json.dumps(sorted(known)))
log["previous_prompt_count"] = len(dump); log["known_ids"] = len(known)
log["previous_sha256"] = sha(p)
import inspect; log["trigrams_source"] = inspect.getsource(SOURCE.overlap.trigrams)
(OUT/"EXPORT_LOG.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
print("ok", len(dump), "prompts,", len(known), "ids; copied", len(log["copied"]), "files")
