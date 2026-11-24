import json, sys, types, shutil
from pathlib import Path
sys.path[:0] = ["/tmp/stub", ".", "base"]
import run_v60_batch as R
calls = []
class P:  # fake problem
    def __init__(s, i): s.id = f"q{i}"
def loader(path): return [P(i) for i in range(20 if "477" in str(path) else 12)]
class B:
    signals = {}
def fake_measure(backend, q, v60, pairs, prefix, cap):
    calls.append((prefix, cap, len(pairs)))
    rows = [dict(id=p.id, seed=s, output_tokens=prefix + cap // 2, correct=True) for p, s in pairs]
    return dict(rows=rows, generated=sum(r["output_tokens"] for r in rows), submitted=0, seconds=0.0), {p.id: {} for p, _ in pairs}
R.measure = fake_measure
fac = lambda: (B(), types.SimpleNamespace(sha256="q"), None, "bind", "fake")
out = Path("/tmp/vb_out"); shutil.rmtree(out, ignore_errors=True)
R.run(Path("m"), out / "smoke", True, "", fac, loader)
m = json.load(open(out / "smoke/manifest.json")); print("smoke", m["status"], m["done"], m["target"], len(calls))
calls.clear(); R.run(Path("m"), out / "full", False, "", fac, loader)
m = json.load(open(out / "full/manifest.json")); n1 = len(calls); print("full", m["status"], m["done"], m["target"], n1)
# resume: delete some files, corrupt one, rerun -> only those recomputed
fs = sorted((out / "full/batches").rglob("*.json")); fs[0].unlink(); fs[5].unlink(); fs[7].write_text("{}")
calls.clear(); R.run(Path("m"), out / "full", False, "", fac, loader)
print("resume recomputed", len(calls), "stale files", len(list((out / "full/batches").rglob("*.stale"))))
assert n1 == len(R.load_variants(Path(".").resolve())) * (3 + 2) * 2 and len(calls) == 3
print("variant order", sorted({c[:2] for c in calls}))
