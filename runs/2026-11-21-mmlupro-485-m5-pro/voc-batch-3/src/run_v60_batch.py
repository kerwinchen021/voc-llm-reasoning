"""voc-batch-N (VARIANTS.json): several v60 variants in one resumable job (development cohorts only).

Each variant changes only the native prefix length and the bounded-answer cap of the v60 cascade
(same candidate/repair steps and late option choice as v60-signal). For every variant, panel, batch
and seed one JSON file is written; existing valid files are skipped, so a restarted job only fills
the gaps. Per-token signals are kept (cheap); option read-outs at checkpoints are not (that was
v60-signal's job).

Usage (package dir): ./run_batch.sh <model_dir> <output_dir> [--smoke] [--only VARIANT]
  --smoke : first batch of the first panel, first seed, for every variant (checks every code path)
"""
import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

from mmlupro_blind_option_vectors import atomic
from mmlupro_fusion_replication_portable import load_package
from mmlupro_route_confirmation import late_choice
from mmlupro_v60_submitted_audit import read
from torch_numeric_readout import score_letter_batch
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc

PANELS = [("mmlupro477", "study/cohort477.jsonl"), ("tabmwp623", "study/cohort623.jsonl")]
SEEDS = [103303, 103307]
BATCH = 8
PLAN = dict(phase="verify-finalize-online-v12-action-gate-v1-v19-answer", locked_v60_arm="greedy")


def load_seeds(package):
    """Seeds from VARIANTS.json ("seeds"), default SEEDS (103303, 103307)."""
    spec = json.loads((package / "VARIANTS.json").read_text())
    seeds = [int(x) for x in spec.get("seeds", SEEDS)]
    assert seeds and len(set(seeds)) == len(seeds), seeds
    return seeds


def load_variants(package):
    spec = json.loads((package / "VARIANTS.json").read_text())
    for v in spec["variants"]:
        assert set(v) >= {"id", "prefix", "cap"}, v
        assert 16 <= v["prefix"] <= 256 and 128 <= v["cap"] <= 1024, v
    return spec["variants"]


def measure(backend, q, v60, pairs, prefix, cap):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    meter = RequestLedger(backend)
    start = perf_counter()
    state = v60.checkpoint(meter, pairs, prefix)
    answers = v60.decode(meter, pairs, state, 0., cap, PLAN["phase"])
    rows = v60.candidate(meter, q, pairs, state, answers, PLAN["locked_v60_arm"])
    add_in, add_out = late_choice(backend, v60.short, pairs, state, rows, score_letter_batch)
    seconds = perf_counter() - start
    generated = meter.generated + add_out
    assert generated == sum(row["output_tokens"] for row in rows)
    signals = {}
    for (p, _), s, a in zip(pairs, state, answers, strict=True):
        sig = {"prefix": backend.take(list(s.reasoning))}
        if a:
            sig["answer"] = backend.take(list(a["token_ids"]))
        signals[p.id] = sig
    return dict(rows=rows, generated=generated, submitted=meter.submitted + add_in, seconds=seconds), signals


def plan_files(package, variants, smoke, only, loader):
    """Yield (variant, panel, cohort_path, offset, seed, relative file) in run order."""
    seeds = load_seeds(package)
    for v in variants:
        if only and v["id"] != only:
            continue
        for name, path in PANELS:
            data = loader(package / path)
            if smoke:
                data = data[:BATCH]
            for offset in range(0, len(data), BATCH):
                for seed in (seeds[:1] if smoke else seeds):
                    yield v, name, path, data, offset, seed, f"{v['id']}/{name}/{offset // BATCH:03d}-{seed}.json"
            if smoke:
                break


def problems(path):
    data, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(path)))
    return data


def run(model, output, smoke, only, backend_factory=None, loader=problems):
    package = Path(__file__).resolve().parent
    variants = load_variants(package)
    if backend_factory is None:
        import torch
        from signal_backend import SignalBackend
        from stochastic_voc import evidence_restart as v60
        prepared, _, _, _ = load_package(package / "base", model)
        q, _, sampling, _, binding = prepared
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The job must see exactly one leased CUDA card (CUDA_VISIBLE_DEVICES).")
        backend = SignalBackend(ModelConfig(id=str(model), revision=portable_voc.REVISION, device="cuda",
                                            dtype="float16", local_files_only=True), sampling)
        device = torch.cuda.get_device_name(0)
    else:  # structural test without a model
        backend, q, v60, binding, device = backend_factory()
    run_id = dict(sha256sums=portable_voc.hash_file(package / "SHA256SUMS"), runtime=binding,
                  q=getattr(q, "sha256", None), device=device, smoke=smoke, plan=PLAN,
                  variants=portable_voc.hash_file(package / "VARIANTS.json"), seeds=load_seeds(package))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    todo = list(plan_files(package, variants, smoke, only, loader))
    receipts = {}
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for v, name, path, data, offset, seed, rel in todo:
            file = output / "batches" / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            batch = data[offset:offset + BATCH]
            ids = [p.id for p in batch]
            if file.exists():
                try:
                    b = read(file)
                    valid = (b["binding"], b["ids"], b["seed"], b["variant"]) == (run_id, ids, seed, v)
                except Exception:
                    valid = False
                if not valid:
                    file.rename(file.with_suffix(".stale"))
            if not file.exists():
                backend.signals.clear()
                arm, signals = measure(backend, q, v60, [(p, seed) for p in batch], v["prefix"], v["cap"])
                atomic(file, dict(binding=run_id, variant=v, panel=name, ids=ids, seed=seed, arm=arm, signals=signals))
            b = read(file)
            for qid, row in zip(ids, b["arm"]["rows"], strict=True):
                assert (row["id"], row["seed"]) == (qid, seed)
            receipts[rel] = portable_voc.hash_file(file)
            atomic(manifest, dict(status="running", target=len(todo), done=len(receipts), receipts=receipts,
                                  binding=run_id))
            print(json.dumps(dict(done=len(receipts), target=len(todo), file=rel)), flush=True)
        atomic(manifest, dict(status="complete", target=len(todo), done=len(receipts), receipts=receipts,
                              binding=run_id))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path); ap.add_argument("output", type=Path)
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--only", default="")
    a = ap.parse_args()
    run(a.model.resolve(), a.output.resolve(), a.smoke, a.only)
