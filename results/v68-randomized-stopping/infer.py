"""Run the assigned policies on the local MPS device, in frozen plan order."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import ModuleType


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / ".cache/v68-eval-src-585a68e"
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
MODEL = ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots" / MODEL_REV
RUNNER = SOURCE / "inference/run_math500.py"
WEIGHTS = SOURCE / "controller/v68/model"
CONTROLLER = SOURCE / "controller/v68/scripts/voc_controller.py"
RUNNER_SHA = "2266bbd9a7c86f762686452c140ab1baedf6d7abe272daf7ab7c138b35ef7f35"
CONTROLLER_SHA = "2ca9b426ae98e216de2258c6509770a8d35e0c5fc081f1dbb1f39e88f00da523"
MODES = {
    "dev": {"random_early", "no_early_exit"},
    "test": {"voc_token_first", "random_stop", "no_early_exit"},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_module(path, expected_hash, *, scheduled=False):
    raw = path.read_bytes()
    if digest(raw) != expected_hash:
        raise ValueError(f"Frozen source hash changed for {path}")
    source = raw.decode()
    if scheduled:
        # A scheduled exit uses exactly the learned STOP's cache and forced readout.
        # A smaller hard cap would instead first attempt to reuse a boxed answer.
        signature = "*, confidence_stop=False):"
        loop = "            for t in range(cap):\n"
        if source.count(signature) != 1 or source.count(loop) != 1:
            raise ValueError("Could not locate the pinned solve() loop")
        source = source.replace(signature, "*, confidence_stop=False, scheduled_stop=None):")
        source = source.replace(loop, loop + (
            "                if t == scheduled_stop:\n"
            "                    a, n_exit = self._exit_answer(o.past_key_values, [])\n"
            '                    return finish(a, "stop", t, n_exit, True)\n'
        ))
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def row_key(row):
    return row["problem_id"], row["seed"], row["method"]


def read_plan(path, questions, phase):
    plan_bytes = path.read_bytes()
    plan = json.loads(plan_bytes)
    keys = {row_key(r) for r in plan}
    expected = {(q, s, m) for q in questions for s in (103303, 103307) for m in MODES[phase]}
    if not questions or len(keys) != len(plan) or keys != expected:
        raise ValueError("Phase plan has unexpected, duplicated or missing question/seed/method rows")
    for row in plan:
        d = row["stop_depth"]
        if d is not None and (type(d) is not int or not 0 <= d < 512):
            raise ValueError(f"Invalid pre-token STOP depth in {row_key(row)}")
        if row["method"] == "random_early" and d is None:
            raise ValueError("Calibration early arm requires an assigned depth")
        if row["method"] in {"voc_token_first", "no_early_exit"} and d is not None:
            raise ValueError(f"Unexpected assigned depth for {row_key(row)}")
    return plan, digest(plan_bytes)


def check_row(row, item, thinking):
    if row_key(row) != row_key(item) or row["assigned_stop_depth"] != item["stop_depth"]:
        raise ValueError("Stored record disagrees with the plan")
    pair = row["problem_id"], row["seed"]
    if not row["think_sha"] or thinking.setdefault(pair, row["think_sha"]) != row["think_sha"]:
        raise ValueError(f"Different thinking samples across paired methods for {pair}")
    if row["generated_tokens"] != sum(row[f] for f in ("think_tokens", "answer_tokens", "exit_tokens")):
        raise ValueError(f"Token accounting mismatch in {row_key(row)}")
    if row["method"] != "voc_token_first":
        depth = row["assigned_stop_depth"]
        if row["action"] == "stop":
            if depth is None or depth != row["answer_tokens"] or not row["forced_exit"]:
                raise ValueError("A scheduled stop did not use the assigned prefix and forced readout")
        elif depth is not None and row["answer_tokens"] >= depth:
            raise ValueError("Assigned pre-token stop was missed")


def main(phase):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    phase_dir = HERE / phase
    r = load_module(RUNNER, RUNNER_SHA)
    questions_path = phase_dir / "questions.jsonl"
    questions = dict(r.read_questions(questions_path))
    r.check_reserved(questions, holdout=False)
    plan, plan_hash = read_plan(phase_dir / "plan.json", questions, phase)
    version_suffix = (f"|plan:{plan_hash}|questions:{digest(questions_path.read_bytes())}"
                      f"|driver:{digest(Path(__file__).read_bytes())}")
    weights_hash = r.sha_files([WEIGHTS / name for name in r.WEIGHT_FILES])
    revision = r.model_revision(str(MODEL), MODEL_REV)
    if revision != "local:816d2349460f" or weights_hash != "f3c929f8f8cf" or r.code_version() != "1e352c568cc7":
        raise ValueError("Frozen Qwen, v68 weights, or controller runtime changed")
    versions = {}
    for method in MODES[phase]:
        source_policy = "voc_token_first" if method == "voc_token_first" else "no_early_exit"
        versions[method] = r.policy_version(source_policy, weights_hash, "float16", "1e352c568cc7") + "|" + method + version_suffix

    out_path = phase_dir / "runs.jsonl"
    with r.lock(out_path):
        existing = r.load_existing(out_path)
        r.check_compatible(existing, revision, versions, "mps/float16")
        if len(existing) > len(plan):
            raise ValueError("Existing run exceeds plan size")
        thinking = {}
        for row, item in zip(existing, plan):
            check_row(row, item, thinking)
        if len(existing) == len(plan):
            print(f"Complete: {len(plan)} validated {phase} records", flush=True)
            return

        voc = load_module(CONTROLLER, CONTROLLER_SHA, scheduled=True)
        if not voc.torch.backends.mps.is_available():
            raise RuntimeError("The preregistered MPS GPU is unavailable")
        ctl = voc.Controller(str(MODEL), str(WEIGHTS), "token_first", "mps", revision=MODEL_REV, dtype="float16")
        # Warm up on a separate synthetic question. Its result is discarded.
        ctl.solve("What is 2 + 2?", seed=0, cap=4)
        start = time.monotonic()
        with out_path.open("a", encoding="utf-8") as out:
            for i in range(len(existing), len(plan)):
                item = plan[i]
                qid, seed, method = row_key(item)
                depth = item["stop_depth"]
                result = ctl.solve(questions[qid], seed=seed, cap=512,
                                   controller=method == "voc_token_first", scheduled_stop=depth)
                row = r.to_record(qid, method, seed, result, revision, versions[method], "mps/float16", ctl.env)
                row["assigned_stop_depth"] = depth
                check_row(row, item, thinking)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{i+1}/{len(plan)} {time.monotonic()-start:.0f}s] "
                      f"{qid} seed={seed} {method} {row['action']} generated={row['generated_tokens']}",
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "test"))
    main(parser.parse_args().phase)
