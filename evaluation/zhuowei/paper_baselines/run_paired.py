"""Run two paper-inspired baselines against the archived, paired v68 MATH-500 holdout."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
HARNESS = ROOT / ".cache/v68-eval-src-585a68e"
MODEL = ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca"
EVIDENCE = ROOT / "results/v68-math500-20261203"
RESULT = ROOT / "results/v68-paper-baselines"
SEEDS = (103303, 103307)
REFERENCES = ("voc_token_first", "no_early_exit")
MODEL_HASH = "local:816d2349460f"
sys.path[:0] = [str(HARNESS / "inference"), str(HARNESS / "controller/v68/scripts")]


def write_records(path, rows):
    tmp = path.with_suffix(".new")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run both policies on one separate development example.")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import run_math500 as harness
    from voc_controller import Controller
    from evaluation.zhuowei.paper_baselines import deer, dynasor

    if not torch.backends.mps.is_available():
        raise RuntimeError("The matched local evaluation requires the Apple MPS device.")
    split = "dev" if args.smoke else "holdout"
    dest = RESULT / "smoke" if args.smoke else RESULT
    dest.mkdir(parents=True, exist_ok=True)
    native_path = dest / "native_runs.jsonl"
    lock = harness.lock(native_path)
    try:
        questions = harness.read_questions(EVIDENCE / split / "questions.jsonl", limit=1 if args.smoke else None)
        ids = [qid for qid, _ in questions]
        seeds = SEEDS[:1] if args.smoke else SEEDS
        archive = harness.load_existing(EVIDENCE / split / "runs.jsonl")
        refs = [r for r in archive if r["problem_id"] in ids and r["method"] in REFERENCES and r["seed"] in seeds]
        if not args.smoke:
            frozen = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines()
            if set(frozen) != set(ids) or len(ids) != 50:
                raise ValueError("The 50-question frozen ID set has changed.")
            actual_pairs = Counter((r["problem_id"], r["seed"], r["method"]) for r in refs)
            expected_pairs = Counter((qid, seed, m) for qid in ids for seed in seeds for m in REFERENCES)
            if actual_pairs != expected_pairs:
                raise ValueError("Archive does not contain exactly two paired reference policies.")
        revision = harness.model_revision(str(MODEL), None)
        if revision != MODEL_HASH or any((r["model_revision"], r["device"]) != (revision, "mps/float16") for r in refs):
            raise ValueError("Model or device does not match the archived runs.")
        methods = [deer, dynasor]
        directory = Path(__file__).parent
        source_digest = harness.sha_files(sorted(directory / f for f in ("deer.py", "dynasor.py", "run_paired.py")) +
                                         [HARNESS / "controller/v68/scripts/voc_controller.py"])
        versions = {mod.METHOD: f"{mod.METHOD}|code:{source_digest}|native1024|mps-fp16" for mod in methods}
        existing = harness.load_existing(native_path)
        harness.check_compatible(existing, revision, versions, "mps/float16")
        done = {(r["problem_id"], r["seed"], r["method"]) for r in existing}
        allowed = {(qid, s, m.METHOD) for qid in ids for s in seeds for m in methods}
        if not done <= allowed or len(done) != len(existing):
            raise ValueError("Duplicated or unexpected resume rows.")
        ctl = None
        (dest / "ids.txt").write_text("".join(qid+"\n" for qid in ids))
        with native_path.open("a") as out:
            for idx, (qid, question) in enumerate(questions):
                for si, seed in enumerate(seeds):
                    # Alternate method order to balance thermal and time-of-day effects.
                    order = methods if (idx + si) % 2 == 0 else methods[::-1]
                    for mod in order:
                        if (qid, seed, mod.METHOD) in done:
                            continue
                        if ctl is None:
                            ctl = Controller(str(MODEL), str(HARNESS / "controller/v68/model"), "token_first", "mps", dtype="float16")
                            if refs and any(r["env"] != ctl.env for r in refs):
                                raise ValueError("Software stack differs from archived runs.")
                            ctl.solve("What is two plus three?", seed=0, cap=4, controller=False)
                        result = mod.solve(ctl, question, seed)
                        row = harness.to_record(qid, mod.METHOD, seed, result, revision, versions[mod.METHOD], "mps/float16", ctl.env)
                        row["paper_audit"] = result["paper_audit"]
                        row["actions"] = [f"{mod.METHOD} native reasoning", str(result["action"]).upper()]
                        if not (row["generated_tokens"] > 0 and row["wall_seconds"] > 0):
                            raise ValueError("Missing inference measurements.")
                        out.write(json.dumps(row, ensure_ascii=False)+"\n")
                        out.flush()
                        done.add((qid, seed, mod.METHOD))
                        print(f"{len(done)}/{len(allowed)}  {mod.METHOD}  {qid}  {seed}  {row['generated_tokens']} tokens  {row['wall_seconds']:.2f}s", flush=True)
        if done != allowed:
            raise ValueError("Incomplete paper baseline runs.")
        write_records(dest / "runs.jsonl", refs + harness.load_existing(native_path))
    finally:
        lock.close()


if __name__ == "__main__":
    main()
