"""Freeze the untouched tail of the original random-stopping evaluation draw."""

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = HERE.parent / "v68-randomized-stopping"
FIXED = HERE.parent / "v68-fixed-budget-transfer"
ORIGINAL_CODE_SHA = "91f5900462ae8d28a0e70b45067bdf490c99315925d8038cb27da986856c6736"
ORIGINAL_MANIFEST_SHA = "b73167237d23b35dddfe6b8900aab003dd4310bb9a4f5c56e71ba90053033bc0"
CALIBRATION_SHA = "d518e8f827f12034e2cfa92c885779d6bf3ce6a4f596e20e56befcc7cdca7c95"


def id_bytes(ids):
    return ("\n".join(ids) + "\n").encode()


def prepare():
    code = ORIGINAL / "prepare.py"
    if hashlib.sha256(code.read_bytes()).hexdigest() != ORIGINAL_CODE_SHA:
        raise ValueError("Original assignment implementation changed")
    prior = runpy.run_path(str(code))
    checked, digest, freeze = prior["checked"], prior["digest"], prior["freeze"]
    original = json.loads(checked(ORIGINAL / "cohorts.json", ORIGINAL_MANIFEST_SHA))
    fixed = json.loads(checked(FIXED / "cohorts.json", original["prior_manifest_sha256"]))
    calibration = json.loads(checked(ORIGINAL / "dev/calibration.json", CALIBRATION_SHA))
    for directory, path, expected in (
        (ORIGINAL, "dev/runs.jsonl", calibration["dev_runs_sha256"]),
        (FIXED, "dev/runs.jsonl", calibration["prior_v68_dev_runs_sha256"]),
        (ORIGINAL, "dev/plan.json", calibration["dev_plan_sha256"]),
        (ORIGINAL, "test/plan.json", calibration["test_plan_sha256"]),
    ):
        checked(directory / path, expected)

    archived = set()
    for path, detail in fixed["prior_sources"].items():
        if path.startswith("outputs/**/"):
            ids = {match.decode() for manifest in (ROOT / "outputs").rglob("manifest.json")
                   for match in re.findall(rb"math500:test/[a-z_]+/[0-9]+\.json", manifest.read_bytes())}
        else:
            ids = set((ROOT / path).read_text().splitlines())
        if len(ids) != detail["unique"] or digest(id_bytes(sorted(ids))) != detail["ids_sha256_sorted"]:
            raise ValueError(f"Archived ID source changed: {path}")
        archived.update(ids)
    if sorted(archived) != fixed["excluded_ids_sorted"] or len(archived) != 153:
        raise ValueError("Archived exclusions disagree with the first manifest")

    exclusions = archived.copy()
    for phase in ("dev", "test"):
        info = fixed["cohorts"][phase]
        ids = checked(FIXED / phase / "ids.txt", info["ids_sha256"]).decode().splitlines()
        checked(FIXED / phase / "questions.jsonl", info["questions_jsonl_sha256"])
        if exclusions.intersection(ids) or len(set(ids)) != info["size"]:
            raise ValueError("Fixed-cap cohorts overlap or have missing IDs")
        exclusions.update(ids)
    if len(exclusions) != 277 or digest(id_bytes(sorted(exclusions))) != original["excluded_ids_sha256"]:
        raise ValueError("Original random-stopping exclusion set changed")
    for phase in ("dev", "test"):
        checked(ORIGINAL / phase / "questions.jsonl", original[phase]["questions_sha256"])
        previous = checked(ORIGINAL / phase / "ids.txt", original[phase]["ids_sha256"]).decode().splitlines()
        if phase == "dev" and set(previous) != set((FIXED / "dev/ids.txt").read_text().splitlines()):
            raise ValueError("Development cohorts disagree")
    dataset = (ROOT / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500/snapshots"
               / fixed["revision"] / "test.jsonl")
    questions = {}
    for raw in checked(dataset, fixed["dataset_file_sha256"]).splitlines():
        row = json.loads(raw)
        qid = "math500:" + row["unique_id"]
        questions[qid] = {"problem_id": qid, **{k: row[k] for k in ("problem", "subject", "level")}}
    ordered = sorted(set(questions) - exclusions)
    random.Random(original["split_seed"]).shuffle(ordered)
    original_ids = (ORIGINAL / "test/ids.txt").read_text().splitlines()
    ids = ordered[len(original_ids):]
    if len(questions) != 500 or len(ordered) != 223 or len(ids) != 123 or ordered[:100] != original_ids:
        raise ValueError("Prior IDs do not match the recorded benchmark draw")

    p = Fraction(calibration["mix_probability_exact"])
    seeds, depths, methods = original["seeds"], original["observed_dev_stop_depths"], original["test_method_order"]
    k = int(p * len(ids) + Fraction(1, 2))
    if p != Fraction(2750, 11831) or k != 29:
        raise ValueError("Frozen scheduling probability differs from calibration")
    schedules = {seed: prior["allocate"](ids, k, depths, "test", seed) for seed in seeds}
    plan = prior["make_plan"](ids, methods, schedules)
    outputs = {
        "ids.txt": id_bytes(ids),
        "questions.jsonl": b"".join((json.dumps(questions[q], ensure_ascii=False) + "\n").encode() for q in ids),
        "plan.json": prior["encode"](plan),
    }
    manifest = {
        "dataset": fixed["dataset"], "revision": fixed["revision"], "dataset_sha256": fixed["dataset_file_sha256"],
        "original_manifest_sha256": ORIGINAL_MANIFEST_SHA, "original_fixed_cap_manifest_sha256": original["prior_manifest_sha256"],
        "original_random_stopping_test_ids_sha256": original["test"]["ids_sha256"],
        "original_calibration_sha256": CALIBRATION_SHA, "original_assignment_code_sha256": ORIGINAL_CODE_SHA,
        "sampling": "Take the remaining 123 IDs, in order, from the original shuffled 223-question population.",
        "excluded_unique": len(exclusions) + len(original_ids),
        "excluded_ids_sha256": digest(id_bytes(sorted(exclusions | set(original_ids)))),
        "split_seed": original["split_seed"], "seeds": seeds, "methods": methods,
        "cap": original["cap"], "observed_dev_stop_depths": depths, "mix_probability_exact": str(p),
        "scheduled_per_seed": k, "test_questions": len(ids), "test_attempts": len(plan),
        "test": {"count": len(ids), "ids_sha256": digest(outputs["ids.txt"]),
                 "questions_sha256": digest(outputs["questions.jsonl"]), "plan_sha256": digest(outputs["plan.json"])},
    }
    for name, data in outputs.items():
        freeze(HERE / "test" / name, data)
    freeze(HERE / "cohorts.json", prior["encode"](manifest))
    print(json.dumps(manifest["test"]))


if __name__ == "__main__":
    prepare()
