"""Model-free structural test of run_v62_collect: real control flow, fake generations."""
import json, sys, types, tempfile, random
from dataclasses import dataclass, replace
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "base")]
import importlib.abc, importlib.machinery, importlib.util
class _Any(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return object
STUB = [r for r in ("tokenizers", "torch", "safetensors", "transformers", "scipy", "sklearn", "pyarrow")
        if importlib.util.find_spec(r) is None]
class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUB:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
    def create_module(self, spec):
        m = _Any(spec.name); m.__path__ = []; return m
    def exec_module(self, module): pass
sys.meta_path.insert(0, _Finder())
import hashlib
if not hasattr(hashlib, "file_digest"):  # local Python 3.10 shim; the GPU image has 3.12
    def _fd(f, name):
        h = hashlib.new(name); h.update(f.read()); return h
    hashlib.file_digest = _fd
import run_v62_collect as R
import numpy as np

@dataclass(frozen=True)
class State:
    problem_id: str; question: str; prompt: tuple; reasoning: tuple; text: str; finish_reason: str; remaining: int; prefix_seed: int; prefix_s: float
    @property
    def id(self): return f"{self.problem_id}/{len(self.reasoning)}/{self.prefix_seed}"

class Tok:
    def decode(self, ids, skip_special_tokens=True): return " ".join(map(str, ids))

class Gen:
    def __init__(self, ids, text): self.token_ids = ids; self.text = text; self.finish_reason = "box"
class Backend:
    def __init__(self): self.signals = R.Recorder(); self.tokenizer = Tok(); self.calls = 0
    def generate_to_box(self, reqs, leading=""):
        assert len(reqs) <= 16 and all(len(r) == 4 and r[1] == R.PROBE and r[3] == "GREEDY" for r in reqs)
        outs = []
        for r in reqs:
            g = Gen([7, 8, 9], "2}"); self.signals.last = g; self.signals[tuple(g.token_ids)] = {"lp": [-0.1, -0.2, -0.05], "ent": [0.4] * 3}; outs.append(g)
        return outs
    def encode(self, text): return [len(text) % 97, 5, 6]
    def take(self, ids): return {"lp": [-0.1] * len(ids), "ent": [0.5] * len(ids), "gap": [1.0] * len(ids)}

class Meter:
    def __init__(self): self.generated = 0; self.submitted = 0

def fake_checkpoint(meter, pairs, cap):
    out = []
    for p, seed in pairs:
        rng = random.Random(f"{p.id}/{seed}"); n = cap if rng.random() > .1 else cap // 2
        out.append(State(p.id, p.question, (1, 2), tuple(range(n)), "x", "length" if n == cap else "think_end", 4608, seed, 0.))
    return out

def fake_extend(backend, states, pairs, cap):
    assert len(states) <= 16
    return [replace(s, reasoning=tuple(s.reasoning) + tuple(range(cap - len(s.reasoning)))) if s.finish_reason == "length" else s for s in states]

class V60:
    checkpoint = staticmethod(fake_checkpoint)
    class short:
        @staticmethod
        def complete_state_input(backend, s): return list(s.prompt) + list(s.reasoning)
        @staticmethod
        def score(p, text): return text.endswith(p.answer + "}")
    @staticmethod
    def decode(meter, pairs, states, temp, cap, phase):
        assert cap == R.CAP and temp == 0.
        return [dict(text="ans", token_ids=[1] * 40, finish_reason="box") for _ in pairs]
    @staticmethod
    def candidate(meter, q, pairs, states, answers, arm):
        rows = []
        for (p, seed), s, a in zip(pairs, states, answers):
            ok = random.Random(f"{p.id}/{seed}/{len(s.reasoning)}").random() < .5
            rows.append(dict(id=p.id, seed=seed, accepted="\\boxed{" + (p.answer if ok else "0") + "}", route="stop",
                             answer=a, correct=ok, output_tokens=len(s.reasoning) + 40, ledger={}))
        return rows

class Gate:
    @staticmethod
    def vector(s): return [len(s.reasoning)] + [0.0] * 8

def fake_scorer(backend, queue):
    return [(case[2][0], 0.3, 1) for case in queue]
R.score_letter_batch = fake_scorer

@dataclass
class P:
    id: str; question: str; answer: str

def loader(path):
    return [P(f"q{i}", f"Q{i}? Answer choices are 1, 2, 3, 4. Give the numerical value.", str(1 + i % 4)) for i in range(40)]

def factory():
    hid = lambda backend, v60, states: np.full((len(states), 4, 8), len(states[0].reasoning), dtype=np.float16)
    return Backend(), types.SimpleNamespace(sha256="fake"), V60, Gate, fake_extend, Meter, {"fake": True}, "cpu", "GREEDY", hid

with tempfile.TemporaryDirectory() as d:
    out = Path(d) / "out"
    R.run(Path("/nonexistent"), out, False, backend_factory=factory, loader=loader)
    m = json.loads((out / "manifest.json").read_text())
    files = sorted((out / "batches").rglob("*.json"))
    spec = json.loads((HERE / "COLLECT.json").read_text())
    expect = sum(((40 + R.BATCH - 1) // R.BATCH) * len(seeds) for _, _, seeds in spec["panels"])
    assert m["status"] == "complete" and m["done"] == expect == len(files), (m["done"], expect, len(files))
    b = json.loads(files[0].read_text()); row = b["rows"][0]
    assert set(row["checkpoints"]) == {str(t) for t in R.CHECKPOINTS} and "restart" in row
    for t, c in row["checkpoints"].items():
        assert c["stop"]["prefix"] == c["reasoning"] and (c["verify"] is None) == (c["finish"] != "length")
        if c["verify"]: assert c["verify"]["prefix"] == c["reasoning"] + 3 + R.VERIFY_EXTRA, c
        assert c["probe"]["n"] == 3 and abs(c["probe"]["conf"] - (-0.35 / 3)) < 1e-6 and c["probe"]["lp"] == [-0.1, -0.2, -0.05], c["probe"]
    closed = [r for f in files for r in json.loads(f.read_text())["rows"] if r["checkpoints"]["64"]["finish"] != "length"]
    assert closed and all(r["checkpoints"]["256"]["reasoning"] == r["checkpoints"]["64"]["reasoning"] for r in closed)
    for f in files:
        b = json.loads(f.read_text()); H = np.load(out / b["hidden"]["file"])
        assert H.shape == (len(b["ids"]), len(R.CHECKPOINTS), 4, 8) == tuple(b["hidden"]["shape"]), H.shape
    mt = files[0].stat().st_mtime
    R.run(Path("/nonexistent"), out, False, backend_factory=factory, loader=loader)   # resume: nothing rewritten
    assert files[0].stat().st_mtime == mt
    h0 = out / json.loads(files[0].read_text())["hidden"]["file"]; h0.unlink()      # missing hidden -> batch redone
    R.run(Path("/nonexistent"), out, False, backend_factory=factory, loader=loader)
    assert h0.exists() and files[0].stat().st_mtime != mt
    R.run(Path("/nonexistent"), Path(d) / "smoke", True, backend_factory=factory, loader=loader)
    sm = json.loads((Path(d) / "smoke/manifest.json").read_text()); assert sm["done"] == 1, sm
    print("structural test ok:", m["done"], "batch files;", len(closed), "rows with thinking closed early; smoke 1 file")
