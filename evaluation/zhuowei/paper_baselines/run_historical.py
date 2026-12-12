"""Run five older external methods on the original v68 MATH-500 holdout, using a resumable sample bank."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluation.zhuowei.paper_baselines import run_paired as previous

STUDY = ROOT / "results/v68-historical-baselines"
SAMPLE = "native_full_for_vote"
VOTE_SEEDS = {
    103303: (103303, 103311, 103313, 103317),
    103307: (103307, 103319, 103321, 103323),
}
ARCHIVED = {"no_early_exit", "voc_token_first", "deer_lam095", "dynasor_i64_k3"}


def key(row):
    return row["problem_id"], row["seed"], row["method"]


def read_archive(split):
    folder = previous.RESULT / "smoke" if split == "dev" else previous.RESULT
    runs = (folder / "runs.jsonl").read_bytes()
    audit = json.loads((folder / "audit.json").read_text())
    sha = hashlib.sha256(runs).hexdigest()
    if audit["errors"] or not audit["coverage_valid"] or audit["runs_sha256"] != sha:
        raise ValueError("Previous evaluation does not match its completed audit")
    return [json.loads(line) for line in runs.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run one unrelated development question.")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    import torch
    import run_math500 as harness
    from voc_controller import Controller
    from evaluation.zhuowei.paper_baselines import paragraph_methods as paragraphs, voting_methods as voting

    if not torch.backends.mps.is_available():
        raise RuntimeError("This matched benchmark requires Apple MPS.")
    revision = harness.model_revision(str(previous.MODEL), None)
    if revision != previous.MODEL_HASH:
        raise ValueError("Local checkpoint differs from the previous MATH-500 run.")
    split = "dev" if args.smoke else "holdout"
    dest = STUDY / "smoke" if args.smoke else STUDY
    dest.mkdir(parents=True, exist_ok=True)
    qs = harness.read_questions(previous.EVIDENCE / split / "questions.jsonl", limit=1 if args.smoke else None)
    ids = [qid for qid, _ in qs]
    anchors = previous.SEEDS[:1] if args.smoke else previous.SEEDS
    archive = read_archive(split)
    if not args.smoke:
        frozen = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines()
        ordered = Counter((q, s, m) for q in ids for s in anchors for m in ARCHIVED)
        if ids != frozen or Counter(map(key, archive)) != ordered:
            raise ValueError("Original four methods must cover every frozen question and seed.")
    source_files = [Path(__file__).parent / filename for filename in (
        "run_historical.py", "paragraph_methods.py", "voting_methods.py", "deer.py", "run_paired.py")]
    source_files += [previous.HARNESS / "controller/v68/scripts/voc_controller.py",
                     previous.HARNESS / "inference/run_math500.py", ROOT / "evaluation/zhuowei/grading.py"]
    digest = harness.sha_files(source_files)
    methods = {voting.NOTHINKING, voting.SC, voting.ESC, *paragraphs.METHODS}
    versions = {m: f"{m}|code:{digest}|mps-fp16" for m in methods | {SAMPLE}}
    native_file = dest / "measured.jsonl"
    with closing(harness.lock(native_file)):
        existing = harness.load_existing(native_file)
        harness.check_compatible(existing, revision, versions, "mps/float16")
        records = {key(r): r for r in existing}
        new_keys = {(q, s, m) for q in ids for s in anchors for m in methods}
        sample_keys = {(q, sub, SAMPLE) for q in ids for s in anchors for sub in VOTE_SEEDS[s]}
        expected = new_keys | sample_keys
        if len(records) != len(existing) or not records.keys() <= expected:
            raise ValueError("Unexpected or repeated record in recovery file.")
        (dest / "ids.txt").write_text("".join(q+"\n" for q in ids))
        ctl = Controller(str(previous.MODEL), str(previous.HARNESS / "controller/v68/model"), "token_first",
                         "mps", dtype="float16")
        if any(r["env"] != ctl.env or r["model_revision"] != revision or r["device"] != "mps/float16"
               for r in archive):
            raise ValueError("The software stack or model/device differs from the comparison rows.")
        if records.keys() != expected:
            ctl.solve("What is two plus three?", seed=0, cap=4, controller=False)

        with native_file.open("a", encoding="utf-8") as out:
            def save(qid, seed, method, result):
                rk = (qid, seed, method)
                if rk in records:
                    return
                r = harness.to_record(qid, method, seed, result, revision, versions[method], "mps/float16", ctl.env)
                r["paper_audit"] = result["paper_audit"]
                r["actions"] = [method, r["action"].upper()]
                if (r["generated_tokens"] <= 0 or r["generated_tokens"] !=
                        r["think_tokens"] + r["answer_tokens"] + r["exit_tokens"] or
                        not math.isfinite(r["wall_seconds"]) or not 0 < r["wall_seconds"] or
                        not 0 <= r["controller_seconds"] <= r["wall_seconds"]):
                    raise ValueError(f"Invalid measured record for {rk}")
                out.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                records[rk] = r
                print(f"{len(records)}/{len(expected)} {qid} {seed} {method} "
                      f"{r['generated_tokens']} tokens {r['wall_seconds']:.2f}s", flush=True)

            for qid, question in qs:
                for seed in anchors:
                    if any((qid, seed, m) not in records for m in paragraphs.METHODS):
                        pair = paragraphs.run_pair(ctl, question, seed)
                        if pair.keys() != set(paragraphs.METHODS):
                            raise ValueError("Missing paragraph method")
                        for method, result in pair.items():
                            save(qid, seed, method, result)
                    if (qid, seed, voting.NOTHINKING) not in records:
                        save(qid, seed, voting.NOTHINKING, voting.generate_sample(ctl, question, seed, nothinking=True))
                    for sub in VOTE_SEEDS[seed]:
                        if (qid, sub, SAMPLE) not in records:
                            save(qid, sub, SAMPLE, voting.generate_sample(ctl, question, sub))
                    bank = [records[qid, sub, SAMPLE] for sub in VOTE_SEEDS[seed]]
                    for method, early in ((voting.SC, False), (voting.ESC, True)):
                        if (qid, seed, method) not in records:
                            save(qid, seed, method, voting.vote_samples(bank, early_stop=early))
        if records.keys() != expected:
            raise ValueError("Incomplete native or voted records")
        previous.write_records(dest / "runs.jsonl", archive + [records[k] for k in sorted(new_keys)])
        print(f"Complete. {len(new_keys)} new evaluated rows and {len(sample_keys)} underlying native samples.", flush=True)


if __name__ == "__main__":
    main()
