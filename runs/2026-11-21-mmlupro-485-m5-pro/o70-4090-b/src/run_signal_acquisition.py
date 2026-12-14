"""Acquire Original70 trajectories with per-token confidence and checkpoint option read-outs.

Development / training data only (MMLU-Pro 477 development, TabMWP 623 author-train).
Purpose: supply the signals missing from the archives so the value of continuing can be
learned (see anytime-stop-offline/RESULT.json). This job makes no policy decision; it only
records, so every output is research acquisition, charged separately from deployment.

Per batch file (8 questions x 1 seed):
  arms.original70        exact baseline() output, regraded with the original scorer
  signals[id]            {"prefix"|"continuation"|"answer": {"lp","ent","gap"}} per emitted token
  readouts[id]           option log-scores at the 256-token state and at answer-token checkpoints

Usage (inside the package directory):  ./run.sh <model_dir> <output_dir> [--smoke]
"""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fusion_replication_portable import load_package
from mmlupro_v60_submitted_audit import read
from signal_backend import SignalBackend
from torch_numeric_readout import token_scores
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc

PANELS = [("mmlupro477", "study/cohort477.jsonl"), ("tabmwp623", "study/cohort623.jsonl")]
SEEDS = [103311, 103313]  # seed replication (o70-seeds, 2026-11-24); original job used 103303, 103307
BATCH = 8
CUE = "\n\nFinal answer: " + r"\boxed{"          # same cue as the archived late read-outs
CHECKPOINTS = (0, 32, 64, 128, 192, 256, 384, 512, 768)


def options_of(question):
    body = question.rsplit(" Answer choices are ", 1)[1]
    return body.split(". Give the numerical value", 1)[0].split(", ")


def answer_context(row):
    """Token context the final-answer request saw (mirrors measure_native_tail_budget.at_cap)."""
    raw, st = row["raw"], row["original_state"]
    if raw["action"] == "STOP":
        ctx = list(st["prompt"]) + list(st["reasoning"])
    else:
        ctx = list(raw["intervention_prefix_token_ids"])
    return ctx + list(raw["finalization_token_ids"])


def readouts(backend, row, question):
    opts = options_of(question)
    suffixes = [backend.encode(o + "}") for o in opts]
    cue = backend.encode(CUE)
    st, raw = row["original_state"], row["raw"]
    out = {"options": opts}
    state_ctx = list(st["prompt"]) + list(st["reasoning"]) + list(raw["finalization_token_ids"])
    out["state256"] = [round(x, 4) for x in token_scores(backend, state_ctx + cue, suffixes)]
    ctx, answer = answer_context(row), list(raw["answer"]["token_ids"])
    marks = {}
    for k in CHECKPOINTS:
        if k >= len(answer):
            break
        marks[str(k)] = [round(x, 4) for x in token_scores(backend, ctx + answer[:k] + cue, suffixes)]
    out["answer"] = marks
    return out


def attach(backend, row):
    st, raw = row["original_state"], row["raw"]
    seg = {"prefix": st["reasoning"], "answer": raw["answer"]["token_ids"]}
    if raw.get("continuation"):
        seg["continuation"] = raw["continuation"]["token_ids"]
    found = {}
    for name, ids in seg.items():
        s = backend.take(ids)
        if s is not None:
            assert len(s["lp"]) == len(ids), (row["problem_id"], name)
        found[name] = s
    return found


def run(model, output, smoke):
    import torch
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    package = Path(__file__).resolve().parent
    prepared, _, _, _ = load_package(package / "base", model)
    q, _, sampling, _, binding = prepared
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The job must see exactly one leased CUDA card (CUDA_VISIBLE_DEVICES).")
    backend = SignalBackend(ModelConfig(id=str(model), revision=portable_voc.REVISION, device="cuda",
                                        dtype="float16", local_files_only=True), sampling)
    run_id = dict(sha256sums=portable_voc.hash_file(package / "SHA256SUMS"), runtime=binding, q=q.sha256,
                  device=torch.cuda.get_device_name(0), smoke=smoke)
    output.mkdir(parents=True, exist_ok=True)
    manifest, receipts, coverage = output / "manifest.json", {}, [0, 0]
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = [(name, path) for name, path in PANELS]
        target = 0
        for name, path in plan:
            n = sum(1 for _ in open(package / path))
            target += ((min(n, BATCH) if smoke else n) + BATCH - 1) // BATCH * (1 if smoke else len(SEEDS))
            if smoke:
                break
        for name, path in plan:
            cohort = package / path
            questions = {json.loads(l)["id"]: json.loads(l) for l in open(cohort)}
            data, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(cohort)))
            bank = {p.id: p for p in data}
            if smoke:
                data = data[:BATCH]
            folder = output / "batches" / name
            folder.mkdir(parents=True, exist_ok=True)
            for offset in range(0, len(data), BATCH):
                batch = data[offset:offset + BATCH]
                ids = [p.id for p in batch]
                for seed in (SEEDS[:1] if smoke else SEEDS):
                    file = folder / f"{offset // BATCH:03d}-{seed}.json"
                    if not file.exists():
                        backend.signals.clear()
                        tick = perf_counter()
                        arm = baseline(backend, q, v60, [(p, seed) for p in batch])
                        gen_seconds = perf_counter() - tick
                        signals = {r["problem_id"]: attach(backend, r) for r in arm["rows"]}
                        tick = perf_counter()
                        with torch.inference_mode():
                            reads = {r["problem_id"]: readouts(backend, r, questions[r["problem_id"]]["question"])
                                     for r in arm["rows"]}
                        atomic(file, dict(binding=run_id, panel=name, ids=ids, seed=seed,
                                          arms={"original70": arm}, signals=signals, readouts=reads,
                                          seconds=dict(generation=gen_seconds, readout=perf_counter() - tick)))
                    b = read(file)
                    assert (b["binding"], b["ids"], b["seed"]) == (run_id, ids, seed)
                    check_arm(b["arms"]["original70"], ids, seed, "original70", bank, parent.regrade)
                    segs = [v for s in b["signals"].values() for v in s.values()]
                    coverage[0] += sum(v is not None for v in segs); coverage[1] += len(segs)
                    receipts[f"{name}/{file.name}"] = portable_voc.hash_file(file)
                    atomic(manifest, dict(status="running", target=target, done=len(receipts), receipts=receipts,
                                          signal_segments=coverage, binding=run_id))
                    print(json.dumps(dict(done=len(receipts), target=target, file=f"{name}/{file.name}",
                                          signal_segments=coverage)), flush=True)
            if smoke:
                break
        atomic(manifest, dict(status="complete", target=target, done=len(receipts), receipts=receipts,
                              signal_segments=coverage, binding=run_id))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="one batch, one seed, first panel")
    args = parser.parse_args()
    run(args.model.resolve(), args.output.resolve(), args.smoke)
