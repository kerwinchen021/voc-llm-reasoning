"""Collect resumable, separately timed MATH-500 attempts for the remaining paper families."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from evaluation.zhuowei.paper_baselines import run_paired as previous

STUDY = ROOT / "results/v68-remaining-baselines"
ARCHIVE = ROOT / "results/v68-historical-baselines"
PACKAGE = "evaluation.zhuowei.paper_baselines."
GROUPS = {
    "online": ("remaining_online", ("s1_b320", "code_stop_default")),
    "thinkbrake": ("thinkbrake_native", ("thinkbrake",)),
    "stream": ("stream_online", ("lynx", "terminator", "thought_calibration", "belt", "os_pruner")),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def descriptor_hash(info):
    encoded = json.dumps(info, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def key(r):
    return r["problem_id"], r["seed"], r["method"]


def archive_rows():
    path = ARCHIVE / "runs.jsonl"
    marker = json.loads((ARCHIVE / "PUBLISHED.json").read_text())
    if marker["runs_sha256"] != digest(path) or marker["attempts"] != 900:
        raise ValueError("The historical comparison does not match its publication.")
    return [json.loads(l) for l in path.read_bytes().splitlines()]


def questions(smoke):
    import run_math500 as h
    split = "dev" if smoke else "holdout"
    qs = h.read_questions(previous.EVIDENCE / split / "questions.jsonl", limit=1 if smoke else None)
    ids = [q for q,_ in qs]
    frozen = (ROOT / "evaluation/zhuowei/holdout50/selected_ids.txt").read_text().splitlines()
    if (smoke and set(ids) & set(frozen)) or (not smoke and ids != frozen):
        raise ValueError("Question cohort mismatch.")
    return qs


def collect(group, smoke):
    import torch
    import run_math500 as h
    from voc_controller import Controller
    if not torch.backends.mps.is_available():
        raise RuntimeError("This benchmark requires Apple MPS.")
    module, methods = GROUPS[group]
    impl = importlib.import_module(PACKAGE + module)
    descriptors = json.loads((STUDY / "methods.json").read_text())
    revision = h.model_revision(str(previous.MODEL), None)
    if revision != previous.MODEL_HASH:
        raise ValueError("Qwen checkpoint does not match the archived comparison.")
    qs = questions(smoke)
    seeds = previous.SEEDS[:1] if smoke else previous.SEEDS
    expected = {(q,s,m) for q,_ in qs for s in seeds for m in methods}
    base_sources = [Path(__file__), Path(impl.__file__), Path(previous.__file__),
                    previous.HARNESS / "controller/v68/scripts/voc_controller.py",
                    previous.HARNESS / "inference/run_math500.py", ROOT / "evaluation/zhuowei/grading.py"]
    versions = {}
    for m in methods:
        dependencies = [ROOT / f for f in descriptors[m]["dependencies"]]
        for name, expected_sha in descriptors[m].get("frozen_artifacts", {}).items():
            if digest(ROOT / name) != expected_sha:
                raise ValueError("Frozen model or configuration changed: " + name)
        versions[m] = f"{m}|code:{h.sha_files(base_sources + dependencies)}|cfg:{descriptor_hash(descriptors[m])}"
    folder = STUDY / "smoke" if smoke else STUDY
    path = folder / (group + ".jsonl")
    archived = archive_rows()
    with closing(h.lock(path)):
        existing = h.load_existing(path)
        done = {key(r) for r in existing}
        if len(done) != len(existing) or not done <= expected:
            raise ValueError("Unexpected or repeated results.")
        h.check_compatible(existing, revision, versions, "mps/float16")
        if done == expected:
            print(f"{group}: already complete ({len(done)} rows).", flush=True)
            return
        ctl = Controller(str(previous.MODEL), str(previous.HARNESS / "controller/v68/model"),
                         "token_first", "mps", dtype="float16")
        if any(r["env"] != ctl.env or r["device"] != "mps/float16" or r["model_revision"] != revision for r in archived):
            raise ValueError("Archived and current model, device or software differ.")
        ctl.solve("What is two plus three?", seed=0, cap=4, controller=False)
        with path.open("a", encoding="utf-8") as handle:
            for i, (qid, question) in enumerate(qs):
                for j, seed in enumerate(seeds):
                    offset = (i + j) % len(methods)
                    for method in methods[offset:] + methods[:offset]:
                        if (qid,seed,method) in done:
                            continue
                        result = impl.run_method(ctl, question, seed, method)
                        r = h.to_record(qid, method, seed, result, revision, versions[method], "mps/float16", ctl.env)
                        r["paper_audit"] = dict(result["paper_audit"], configuration_sha256=descriptor_hash(descriptors[method]))
                        if not (r["generated_tokens"] == r["think_tokens"] + r["answer_tokens"] + r["exit_tokens"]
                                and r["input_tokens"] > 0 and r["generated_tokens"] > 0 and math.isfinite(r["wall_seconds"])
                                and r["wall_seconds"] > 0 and 0 <= r["controller_seconds"] <= r["wall_seconds"]):
                            raise ValueError(f"Unusable measurement for {key(r)}")
                        handle.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
                        handle.flush()
                        done.add(key(r))
                        print(f"{group} {len(done)}/{len(expected)} {qid} {seed} {method}: "
                              f'{r["generated_tokens"]} tokens, {r["wall_seconds"]:.2f}s', flush=True)
        if done != expected:
            raise ValueError("Incomplete evaluation group.")


def combine():
    import run_math500 as h
    qs = questions(False)
    prior = archive_rows()
    keys = {key(r) for r in prior}
    if len(keys) != 900:
        raise ValueError("Expected 900 distinct reference decisions.")
    added = []
    for group, (_, methods) in GROUPS.items():
        new = h.load_existing(STUDY / (group + ".jsonl"))
        expected = Counter((q,s,m) for q,_ in qs for s in previous.SEEDS for m in methods)
        if Counter(map(key, new)) != expected or keys.intersection(expected.keys()):
            raise ValueError("Incomplete or duplicate results for " + group)
        added.extend(new)
    (STUDY / "ids.txt").write_text("".join(q+"\n" for q,_ in qs))
    previous.write_records(STUDY / "runs.jsonl", prior + added)
    print(f"{len(prior)} archived and {len(added)} new measured decisions.", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("group", choices=[*GROUPS, "combine"])
    a.add_argument("--smoke", action="store_true")
    args = a.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    if args.group == "combine":
        combine()
    else:
        collect(args.group, args.smoke)
