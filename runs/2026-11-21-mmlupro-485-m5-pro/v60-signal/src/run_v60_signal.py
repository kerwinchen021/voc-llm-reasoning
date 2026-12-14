"""v60 bounded stream with per-token confidence signals and checkpoint read-outs (development only).

Same cohorts and seeds as signal-acquisition (MMLU-Pro 477 development, TabMWP 623 author-train;
seeds 103303/103307), so Original70 trajectories and signals from that job are reused as the
"continue to Original70" action. Here we run one v60 arm at the 512 answer cap (64-token native
prefix, bounded answer, the v60 candidate/repair steps and the archived late option choice) and
read the option scores at answer checkpoints; checkpoints <= 448 stand in for the shorter caps
(the bounded answer is the same native stream truncated earlier).

Per batch file: arms.v60_512 (exact measure() output), signals[id] (prefix / answer, lp-ent-gap per
token), readouts[id] (state64 and answer checkpoints), seconds.

Usage (package dir): ./run.sh <model_dir> <output_dir> [--smoke]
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
from signal_backend import SignalBackend
from torch_numeric_readout import score_letter_batch, token_scores
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc

PANELS = [("mmlupro477", "study/cohort477.jsonl"), ("tabmwp623", "study/cohort623.jsonl")]
SEEDS = [103303, 103307]
BATCH = 8
CAP = 512
CUE = "\n\nFinal answer: " + r"\boxed{"
CHECKPOINTS = (0, 32, 64, 128, 224, 320, 384, 448)
# v60 settings recorded in the 847-question registration (mmlupro-cap512-independent-847/REGISTRATION.json)
PLAN = dict(phase="verify-finalize-online-v12-action-gate-v1-v19-answer", locked_v60_arm="greedy")


def options_of(question):
    body = question.rsplit(" Answer choices are ", 1)[1]
    return body.split(". Give the numerical value", 1)[0].split(", ")


def measure(backend, q, v60, scorer, pairs, questions):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    meter = RequestLedger(backend)
    start = perf_counter()
    state = v60.checkpoint(meter, pairs, 64)
    answers = v60.decode(meter, pairs, state, 0., CAP, PLAN["phase"])
    rows = v60.candidate(meter, q, pairs, state, answers, PLAN["locked_v60_arm"])
    add_in, add_out = late_choice(backend, v60.short, pairs, state, rows, scorer)
    seconds = perf_counter() - start
    generated = meter.generated + add_out
    assert generated == sum(row["output_tokens"] for row in rows)
    arm = dict(rows=rows, generated=generated, submitted=meter.submitted + add_in, seconds=seconds)
    # signals and read-outs (research acquisition; not part of the arm's bill)
    signals, reads = {}, {}
    tick = perf_counter()
    import torch
    with torch.inference_mode():
        for (p, seed), s, a, row in zip(pairs, state, answers, rows, strict=True):
            sig = {"prefix": backend.take(list(s.reasoning))}
            opts = options_of(questions[p.id]["question"])
            suffixes = [backend.encode(o + "}") for o in opts]
            cue = backend.encode(CUE)
            entry = {"options": opts, "answer": {}}
            if s.finish_reason != "eos":
                ctx = list(v60.short.complete_state_input(backend, s))
                entry["state64"] = [round(x, 4) for x in token_scores(backend, ctx + cue, suffixes)]
                if a:
                    ans = list(a["token_ids"])
                    sig["answer"] = backend.take(ans)
                    for k in CHECKPOINTS:
                        if k >= len(ans):
                            break
                        entry["answer"][str(k)] = [round(x, 4) for x in token_scores(backend, ctx + ans[:k] + cue, suffixes)]
            signals[p.id], reads[p.id] = sig, entry
    return arm, signals, reads, perf_counter() - tick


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
    # CUDA twin of study/numeric_checkpoint_development.score_letter_batch (that one needs Apple mlx):
    # same length-normalized option log-score, top-2 margin and paid+len(best) charge.
    scorer = score_letter_batch
    run_id = dict(sha256sums=portable_voc.hash_file(package / "SHA256SUMS"), runtime=binding, q=q.sha256,
                  device=torch.cuda.get_device_name(0), smoke=smoke, plan=PLAN, cap=CAP)
    output.mkdir(parents=True, exist_ok=True)
    manifest, receipts, coverage = output / "manifest.json", {}, [0, 0]
    with (output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = 1 if smoke else sum((sum(1 for _ in open(package / p)) + BATCH - 1) // BATCH for _, p in PANELS) * len(SEEDS)
        for name, path in PANELS:
            cohort = package / path
            questions = {json.loads(l)["id"]: json.loads(l) for l in open(cohort)}
            data, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(cohort)))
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
                        arm, signals, reads, rsec = measure(backend, q, v60, scorer, [(p, seed) for p in batch], questions)
                        atomic(file, dict(binding=run_id, panel=name, ids=ids, seed=seed, arms={"v60_512": arm},
                                          signals=signals, readouts=reads, seconds=dict(arm=arm["seconds"], readout=rsec)))
                    b = read(file)
                    assert (b["binding"], b["ids"], b["seed"]) == (run_id, ids, seed)
                    for qid, row in zip(ids, b["arms"]["v60_512"]["rows"], strict=True):
                        assert (row["id"], row["seed"]) == (qid, seed)
                    segs = [v for s in b["signals"].values() for v in s.values()]
                    coverage[0] += sum(v is not None for v in segs); coverage[1] += len(segs)
                    receipts[f"{name}/{file.name}"] = portable_voc.hash_file(file)
                    atomic(manifest, dict(status="running", target=target, done=len(receipts), receipts=receipts,
                                          signal_segments=coverage, binding=run_id))
                    print(json.dumps(dict(done=len(receipts), target=target, file=f"{name}/{file.name}")), flush=True)
            if smoke:
                break
        atomic(manifest, dict(status="complete", target=target, done=len(receipts), receipts=receipts,
                              signal_segments=coverage, binding=run_id))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.model.resolve(), args.output.resolve(), args.smoke)
