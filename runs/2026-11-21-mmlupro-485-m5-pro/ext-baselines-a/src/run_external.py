"""ext-baselines-A: training-free early-exit baselines replayed on native Qwen3 thinking (development cohorts only).

For every (question, seed) the job writes, once, everything the offline evaluator needs to replay
the published stopping rules (DEER, CoDE-Stop, Dynasor-CoT, answer-convergence ES, HALT-CoT,
s1 budget forcing) plus the NoThinking arm:

  native   : native thinking (default sampling T=0.6, top-p 0.95, top-k 20), budget THINK tokens
  full     : full answer after the native thinking (sampled, stops at the first complete numeric box)
  nothink  : NoThinking prefill "Okay, I think I have finished thinking.</think>" then the answer
  probes   : at every paragraph end, every GRID tokens and at the end of thinking, a greedy trial
             answer prefix + "\\n</think>\\n\\n" + INDUCE, stopped at the closing box (<= PROBE tokens),
             with per-token log-probability and entropy of the untempered distribution.

One JSON file per (panel, batch of 8, seed); existing valid files are skipped (resumable).
Usage (package dir): ./run.sh <model_dir> <output_dir> [--smoke]
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import perf_counter

PANELS = [("mmlupro477", "study/cohort477.jsonl"), ("tabmwp623", "study/cohort623.jsonl")]
SEEDS = [103303, 103307, 103311, 103313]
BATCH = 8
THINK = 1024
ANSWER = 512
PROBE = 24
GRID = 64
MIN_T = 16
INDUCE = "The final answer is $\\boxed{"
NOTHINK = "Okay, I think I have finished thinking.\n"
WAIT_WORDS = ("Wait", "But wait", "Hmm", "Alternatively", "Let me double", "Let me check", "Let me verify",
              "But let me", "Let me re", "Double-check", "Oh wait")
CONFIG = dict(think=THINK, answer=ANSWER, probe=PROBE, grid=GRID, min_t=MIN_T, induce=INDUCE, nothink=NOTHINK,
              wait_words=WAIT_WORDS, seeds=SEEDS, batch=BATCH, probe_sampling="greedy")


def atomic(path, content):
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(content, allow_nan=False) + "\n")
    stage.replace(path)


def derived(seed, qid, salt):
    return int(hashlib.sha256(f"ext-a/{seed}/{qid}/{salt}".encode()).hexdigest(), 16) % (2 ** 31)


def positions(backend, thought):
    """Probe positions in a thinking sequence (without the closing think token)."""
    L = len(thought)
    par, wait = set(), set()
    tail = ""
    for i, tok in enumerate(thought):
        tail = (tail + backend.tokenizer.decode([tok]))[-2:]
        if tail == "\n\n" and MIN_T <= i + 1 < L:
            t = i + 1
            par.add(t)
            nxt = backend.tokenizer.decode(thought[t:t + 6]).lstrip()
            if nxt.startswith(WAIT_WORDS):
                wait.add(t)
    grid = {t for t in range(GRID, L, GRID)}
    pos = sorted(par | grid | {L}) if L >= 1 else []
    return pos, par, grid, wait


def stats(sig, n):
    if not sig:
        return dict(lp=[], ent0=None)
    return dict(lp=[round(x, 4) for x in sig["lp"][:n]], ent0=sig["ent"][0] if sig["ent"] else None)


def grade(grader_fn, text, problem):
    g = grader_fn(text, problem.answer, problem.grader)
    return dict(pred=g.prediction, correct=bool(g.correct), status=g.status)


class Recorder(dict):
    """SignalBackend keys signals by token sequence, so identical probe outputs would collide.
    The backend stores each Generation's signals right after creating it; keep them per object."""
    def __init__(self):
        super().__init__()
        self.by_obj, self.last = {}, None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.by_obj[id(self.last)] = value

    def clear(self):
        super().clear()
        self.by_obj.clear()


def install_recorder(backend, module):
    backend.signals = Recorder()
    original = module.Generation

    def make(*args, **kwargs):
        obj = original(*args, **kwargs)
        backend.signals.last = obj
        return obj
    module.Generation = make


def measure(backend, batch, seed, grader_fn, greedy, complete_box):
    t0 = perf_counter()
    prompts = [backend.prepare(p.question) for p in batch]
    native = backend.generate_many([(pr, THINK, derived(seed, p.id, "think"), True, None)
                                    for pr, p in zip(prompts, batch, strict=True)])
    t_native = perf_counter() - t0
    rows = []
    full_req, nt_req, probe_req, probe_key = [], [], [], []
    end = backend.encode("\n</think>\n\n")
    induce = backend.encode(INDUCE)
    nothink = backend.encode(NOTHINK) + [backend.think_end] + backend.encode("\n\n")
    for k, (p, pr, g) in enumerate(zip(batch, prompts, native, strict=True)):
        thought = list(g.token_ids)
        closed = g.finish_reason == "think_end"
        if closed:
            thought = thought[:-1]
        pos, par, grid, wait = positions(backend, thought)
        rows.append(dict(id=p.id, seed=seed, think_tokens=len(g.token_ids), think_finish=g.finish_reason,
                         thought_len=len(thought), par=sorted(par), grid=sorted(grid), wait=sorted(wait), probes=[]))
        full_req.append((pr + list(g.token_ids) + backend.finalization_suffix(g), ANSWER, derived(seed, p.id, "answer"), None))
        nt_req.append((pr + nothink, ANSWER, derived(seed, p.id, "nothink"), None))
        for t in pos:
            probe_req.append((pr + thought[:t] + end + induce, PROBE, 0, greedy))
            probe_key.append((k, t))
    t1 = perf_counter()
    full = backend.generate_to_box(full_req)
    t_full = perf_counter() - t1
    t1 = perf_counter()
    nt = backend.generate_to_box(nt_req)
    t_nt = perf_counter() - t1
    for row, f, n, p in zip(rows, full, nt, batch, strict=True):
        row["full"] = dict(n=len(f.token_ids), finish=f.finish_reason, text=f.text[-400:], **grade(grader_fn, f.text, p))
        row["nothink"] = dict(n=len(n.token_ids), finish=n.finish_reason, text=n.text[-400:], **grade(grader_fn, n.text, p))
    t1 = perf_counter()
    probe_tokens = 0
    for i in range(0, len(probe_req), 16):
        out = backend.generate_to_box(probe_req[i:i + 16], leading=INDUCE)
        for (k, t), o in zip(probe_key[i:i + 16], out, strict=True):
            text = INDUCE + o.text
            box = complete_box(text)
            pr = dict(t=t, n=len(o.token_ids), finish=o.finish_reason, text=o.text[:80],
                      **stats(backend.signals.by_obj.get(id(o)), len(o.token_ids)),
                      **grade(grader_fn, box if box else text, batch[k]))
            rows[k]["probes"].append(pr)
            probe_tokens += len(o.token_ids)
        backend.signals.clear()
    t_probe = perf_counter() - t1
    return dict(rows=rows, seconds=dict(native=t_native, full=t_full, nothink=t_nt, probes=t_probe,
                                        total=perf_counter() - t0),
                probe_requests=len(probe_req), probe_tokens=probe_tokens)


def plan_files(package, smoke, loader):
    for name, path in PANELS:
        data = loader(package / path)
        if smoke:
            data = data[:BATCH]
        for offset in range(0, len(data), BATCH):
            for seed in (SEEDS[:1] if smoke else SEEDS):
                yield name, data, offset, seed, f"{name}/{offset // BATCH:03d}-{seed}.json"


def run(model, output, smoke, env=None):
    package = Path(__file__).resolve().parent
    if env is None:
        import torch
        import portable_voc
        from mmlupro_fusion_replication_portable import load_package
        from signal_backend import SignalBackend
        from stochastic_voc.short_path import complete_box
        from voc_baseline.config import DataConfig, ModelConfig, SamplingConfig
        from voc_baseline.data import load_problems
        from voc_baseline.grading import grade_answer
        prepared, _, _, _ = load_package(package / "base", model)
        q, _, sampling, _, binding = prepared
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The job must see exactly one leased CUDA card (CUDA_VISIBLE_DEVICES).")
        backend = SignalBackend(ModelConfig(id=str(model), revision=portable_voc.REVISION, device="cuda",
                                            dtype="float16", local_files_only=True), sampling)
        import signal_backend
        install_recorder(backend, signal_backend)
        device = torch.cuda.get_device_name(0)
        greedy = SamplingConfig(temperature=0.0, top_p=1.0, top_k=0)
        loader = lambda path: load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None,
                                                       path=str(path)))[0]
        hash_file = portable_voc.hash_file
    else:  # structural test without a model
        backend, binding, device, greedy, loader, grade_answer, complete_box, hash_file = env
    run_id = json.loads(json.dumps(dict(sha256sums=hash_file(package / "SHA256SUMS"), runtime=binding,
                                        device=device, smoke=smoke, config=CONFIG)))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    todo = list(plan_files(package, smoke, loader))
    receipts = {}
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, data, offset, seed, rel in todo:
            file = output / "batches" / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            batch = data[offset:offset + BATCH]
            ids = [p.id for p in batch]
            if file.exists():
                try:
                    b = json.loads(file.read_text())
                    valid = (b["binding"], b["ids"], b["seed"]) == (run_id, ids, seed)
                except Exception:
                    valid = False
                if not valid:
                    file.rename(file.with_suffix(".stale"))
            if not file.exists():
                backend.signals.clear()
                arm = measure(backend, batch, seed, grade_answer, greedy, complete_box)
                atomic(file, dict(binding=run_id, panel=name, ids=ids, seed=seed, arm=arm))
            b = json.loads(file.read_text())
            assert [r["id"] for r in b["arm"]["rows"]] == ids
            receipts[rel] = hash_file(file)
            atomic(manifest, dict(status="running", target=len(todo), done=len(receipts), receipts=receipts,
                                  binding=run_id))
            print(json.dumps(dict(done=len(receipts), target=len(todo), file=rel,
                                  s=round(b["arm"]["seconds"]["total"], 1))), flush=True)
        atomic(manifest, dict(status="complete", target=len(todo), done=len(receipts), receipts=receipts,
                              binding=run_id))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path); ap.add_argument("output", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.model.resolve(), a.output.resolve(), a.smoke)
