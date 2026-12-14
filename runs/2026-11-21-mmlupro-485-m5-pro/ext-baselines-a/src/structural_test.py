"""Structural test of run_external.py without a model (character-level fake backend).

Checks: every code path runs; files are resumable (second run skips, a corrupted file is renamed
.stale and rebuilt); probe positions are well-formed; identical probe outputs keep separate signals;
grading of probes/full/nothink answers works on the real cohort files.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "base")]

import run_external as rx  # noqa: E402
from stochastic_voc.short_path import complete_box  # noqa: E402
from voc_baseline.config import DataConfig  # noqa: E402
from voc_baseline.data import load_problems  # noqa: E402
from voc_baseline.grading import grade_answer  # noqa: E402
from voc_baseline.inference import Generation  # noqa: E402
import hashlib  # noqa: E402


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i > 3)


class Fake:
    think_end, eos = 1, 2

    def __init__(self):
        self.tokenizer = Tok()
        self.signals = {}
        self.calls = 0
        rx.install_recorder(self, sys.modules[__name__])

    def encode(self, text):
        return [1] if text == "</think>" else [ord(c) for c in text]

    def prepare(self, question):
        return self.encode("Q:" + question[:30] + "<think>\n")

    def finalization_suffix(self, g):
        return self.encode("\n\n") if g.finish_reason == "think_end" else self.encode("\n</think>\n\n")

    def _emit(self, ids, reason):
        o = Generation(ids, Tok().decode(ids), reason, 0.0)
        self.signals.last = o  # mimic: the backend stores signals right after creating the Generation
        self.signals[tuple(ids)] = dict(lp=[-0.01 * (k + 1) for k in range(len(ids))],
                                        ent=[0.1 * len(ids)] * len(ids), gap=[1.0] * len(ids))
        return o

    def generate_many(self, requests):
        out = []
        for prefix, budget, seed, reasoning, _ in requests:
            body = ""
            k = 0
            while len(body) < budget - 40:
                body += ("Wait, let me check step %d.\n\n" if k % 3 == 1 else "Compute part %d now.\n\n") % k
                k += 1
            ids = [ord(c) for c in body][: budget - 1]
            if seed % 2:
                out.append(self._emit(ids + [1], "think_end"))
            else:
                out.append(self._emit([ord(c) for c in (body * 3)][:budget], "length"))
        return out

    def generate_to_box(self, requests, leading=""):
        self.calls += 1
        out = []
        for prefix, budget, seed, sample in requests:
            text = "42}$." if leading else "So the answer is \\boxed{%d}$." % (seed % 3)
            out.append(self._emit([ord(c) for c in text][:budget], "box"))
        return out


def main():
    package = HERE
    loader = lambda path: load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None,
                                                   path=str(path)))[0]
    hash_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    backend = Fake()
    env = (backend, {"fake": True}, "fake", object(), loader, grade_answer, complete_box, hash_file)
    out = Path(tempfile.mkdtemp())
    try:
        rx.run(Path("/nonexistent"), out, True, env=env)
        files = sorted((out / "batches").rglob("*.json"))
        assert len(files) == len(rx.PANELS), files
        for f in files:
            b = json.loads(f.read_text())
            for r in b["arm"]["rows"]:
                ts = [p["t"] for p in r["probes"]]
                assert ts == sorted(set(ts)) and ts[-1] == r["thought_len"], ts
                assert set(r["wait"]) <= set(r["par"]) and r["wait"], r["wait"]
                assert all(p["lp"] and p["pred"] == "42" for p in r["probes"]), r["probes"][0]
                assert r["full"]["pred"] is not None and r["nothink"]["pred"] is not None
                assert r["think_finish"] in ("think_end", "length")
        calls = backend.calls
        rx.run(Path("/nonexistent"), out, True, env=env)
        assert backend.calls == calls, "resume must skip valid files"
        files[0].write_text("{}")
        rx.run(Path("/nonexistent"), out, True, env=env)
        assert files[0].with_suffix(".stale").exists() and json.loads(files[0].read_text())["arm"]
        m = json.loads((out / "manifest.json").read_text())
        assert m["status"] == "complete" and m["done"] == m["target"] == len(rx.PANELS)
        print("structural test OK:", len(files), "files;",
              sum(len(r["probes"]) for f in files for r in json.loads(f.read_text())["arm"]["rows"]), "probes")
    finally:
        shutil.rmtree(out)


if __name__ == "__main__":
    main()
