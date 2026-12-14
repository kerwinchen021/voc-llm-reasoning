"""Frozen, same-engine repeated stopping rules and their training-only cost models."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.audit_compare_study import digest, require
from voc_controller.pipeline import read_jsonl, write_json


STUDY = Path("artifacts/sequential-stopping-20261113")
BANK = Path("examples/cohorts/sequential-stopping-20261113")
PRIVATE = Path("outputs/sequential-stopping-cloud")
LEVELS = (128, 256, 384, 512, 640, 768)
PRICES = (.01, .025, .04, .06, .08, .1, .15, .25, .4)
THRESHOLDS = (.5, .65, .75, .85, .95)
SEED = 42
MAX_ANSWER = 4096
FIT_N, EVAL_N = 128, 192
PRIMARY_PRICE = .04
MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def prepare(reader_python, reader_path):
    from scripts.audit_dense_stop import official
    from scripts.token004_design import COHORT, exclusions
    require(not BANK.exists(), "This question bank already exists")
    ids, texts = exclusions()
    for path in COHORT.glob("*.jsonl"):
        for record in read_jsonl(path):
            ids.add(record["id"])
            texts.add(" ".join(record["question"].split()))
    # This prior exclusion helper also loads other registered cohorts, including quality-speed.
    approved = json.loads((COHORT / "manifest.json").read_text())["new_stage_hard_limit_usd"]
    previous = json.loads(Path("artifacts/quality-speed-20261113/CLEANUP.json").read_text())
    prior = previous["cumulative_planning_usd"]
    require(previous["running_instances"] == 0 and prior + 4.50 <= approved, "Unreconciled budget")
    source = Path("outputs/pinned-gsm8k/train.parquet")
    pin = json.loads(Path("examples/cohorts/quality-speed-20261113/manifest.json").read_text())
    require(digest(source) == pin["official_train_parquet_sha256"], "Changed official data")
    pool = []
    for i, row in enumerate(official(reader_python, reader_path, splits=("train",))["train"]):
        pid = f"gsm8k:train:{i}"
        key = " ".join(row["question"].split())
        if pid in ids or key in texts:
            continue
        texts.add(key)
        rank = hashlib.sha256(("seq-stop-1|" + pid + "|" + key).encode()).digest()
        pool.append((rank, {"id": pid, "question": row["question"],
                            "answer": row["answer"].rsplit("####", 1)[1].strip()}))
    selected = [row for _, row in sorted(pool)[:FIT_N + EVAL_N]]
    require(len(selected) == FIT_N + EVAL_N, "Insufficient new questions")
    BANK.mkdir(parents=True)
    for role, rows in (("fit", selected[:FIT_N]), ("evaluation", selected[FIT_N:])):
        if role == "evaluation":
            rows = [{"id": r["id"], "question": r["question"]} for r in rows]
        (BANK / (role+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in rows))
    write_json(BANK / "manifest.json", dict(
        fit=FIT_N, evaluation=EVAL_N, levels=LEVELS, prices=PRICES, confidence=THRESHOLDS,
        primary_price=PRIMARY_PRICE, seed=SEED, batch=8, answer_cap=MAX_ANSWER, model=MODEL_ID,
        revision=REVISION, backend="vllm-0.11.2 eager FP16 no prefix caching",
        fit_sha256=digest(BANK/"fit.jsonl"), eval_sha256=digest(BANK/"evaluation.jsonl"),
        official_train_sha256=digest(source), prior_planning_usd=prior,
        incremental_cap_usd=4.50, cumulative_authorized_usd=approved,
        paired_repetitions=1, matched_token_targets=[500,600,700,800,900,1000],
        matched_accuracy_targets=[.65,.70,.75,.80,.85], reference_caps=[256,384,512],
        matched_method="attainable expected mixtures independent of the question; include direct discrete points",
        baseline_families=["fixed","confidence","gain_only"], primary_family="predicted_cost",
        diagnostic_family="constant_cost", bootstrap_question_samples=2000))


def policy_grid():
    rows = []
    for cap in LEVELS:
        rows.append(("fixed", cap, 0.))
        rows.append(("gain_only", cap, 0.))
        rows.extend(("confidence", cap, t) for t in THRESHOLDS)
        for family in ("constant_cost", "predicted_cost"):
            rows.extend((family, cap, price) for price in PRICES)
    return rows


def policy_id(policy):
    family, cap, value = policy
    return f"{family}/{cap}/{value:g}"


def causal_features(question, prompt_length, text):
    # Only fields visible at this checkpoint enter the controller.
    tail = text[-360:].lower()
    return np.asarray([np.log1p(prompt_length), np.log1p(len(question)),
                       np.log1p(len(re.findall(r"\d+", question))), np.log1p(len(text)),
                       np.log1p(len(re.findall(r"\d+", tail))), np.log1p(tail.count("=")),
                       np.log1p(tail.count("\n")), float(bool(re.search(r"\b(wait|instead|actually|mistake)\b", tail))),
                       float(bool(re.search(r"\b(answer|therefore|thus|hence|total is)\b", tail))),
                       float("\\boxed" in tail), float(bool(re.search(r"[=+*/-]\s*$", tail)))])


def regress(x, targets):
    center, scale = x.mean(axis=0), np.maximum(.15, x.std(axis=0))
    xx = np.clip((x-center)/scale, -4, 4)
    mean = targets.mean(axis=0)
    coef = np.linalg.solve(xx.T @ xx + 32 * np.eye(xx.shape[1]), xx.T @ (targets-mean))
    return dict(center=center.tolist(), scale=scale.tolist(), intercept=mean.tolist(), coef=coef.tolist())


def project(head, x):
    xx = np.clip((x-np.asarray(head["center"]))/head["scale"], -4, 4)
    return np.asarray(head["intercept"]) + xx @ np.asarray(head["coef"])


def fit(traces):
    from voc_baseline.grading import grade_answer
    gold = {r["id"]: r["answer"] for r in read_jsonl(BANK/"fit.jsonl")}
    require(len(traces) == len(gold) == FIT_N and {r["id"] for r in traces} == set(gold),
            "Fitting must see exclusively the registered training questions")
    groups = {level: [] for level in LEVELS[:-1]}
    for trace in traces:
        nodes = trace["nodes"]
        for index, node in enumerate(nodes[:-1]):
            if node["reason_finish"] != "length":
                continue
            x = causal_features(trace["question"], len(trace["prompt"]), node["reason_text"])
            targets = []
            for j in range(index, len(LEVELS)):
                end = nodes[min(j, len(nodes)-1)]
                correct = grade_answer(end["final_text"], gold[trace["id"]], "numeric_v2").correct
                targets.extend((float(correct), (len(end["reason_ids"])-len(node["reason_ids"])+len(end["final_ids"]))/1024))
            groups[node["level"]].append((x, targets))
    heads = {}
    for level, data in groups.items():
        require(len(data) >= 8, "Too few training paths for stage " + str(level))
        x, y = zip(*data)
        heads[str(level)] = regress(np.asarray(x), np.asarray(y))
    return dict(heads=heads, features=11, ridge=32., fit_ids=[r["id"] for r in traces],
                levels=LEVELS, prices=PRICES, fit_bank_sha256=digest(BANK/"fit.jsonl"))


def forecasts(model, level, x):
    value = project(model["heads"][str(level)], x).reshape(-1, 2)
    value[:, 0] = np.clip(value[:, 0], 0, 1)
    levels = [d for d in LEVELS if d >= level]
    value[:, 1] = np.clip(value[:, 1] * 1024, 0, [MAX_ANSWER+d-level for d in levels])
    return value


def should_stop(policy, level, finish, forecast):
    family, cap, value = policy
    if level >= cap or finish != "length":
        return True
    if family == "fixed":
        return False
    if family == "confidence":
        return bool(forecast[0, 0] >= value)
    if family not in ("gain_only", "constant_cost", "predicted_cost"):
        raise ValueError("Invalid stopping family")
    plans = [d for d in LEVELS if level <= d <= cap]
    probs = forecast[:len(plans), 0]
    costs = forecast[:len(plans), 1] if family == "predicted_cost" else np.asarray(plans) - level
    utilities = probs - value * costs / 1024
    # Prefer stopping on a tie. If a later plan wins, execute only one chunk and replan.
    return bool(utilities[0] >= max(utilities[1:]) - 1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reader-python")
    parser.add_argument("--reader-path")
    args = parser.parse_args()
    prepare(args.reader_python, args.reader_path)
