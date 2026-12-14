"""Local final-answer grading after both studies' output and lock audits."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.analyze_repeated_pilot import analyze as analyze_pilot, confidence
from scripts.audit_compare_study import digest, require
from scripts.external_controls import audit_external_root, values_for_repeats, choose_validation, registered
from scripts.repeated_pilot_design import BANK, validate_bank
from scripts.repeated_pilot_model import arrays, decisions, policy_values
from voc_controller.pipeline import read_jsonl, write_json


def comparison(a, b, bootstrap):
    saving = 1 - a[:, 1].mean() / b[:, 1].mean()
    draws = 1 - a[bootstrap, 1].mean(axis=1) / b[bootstrap, 1].mean(axis=1)
    return dict(difference=confidence(a, b, bootstrap), token_saving=float(saving),
                token_saving_ci95=np.quantile(draws, [.025, .975]).tolist())


def analyze(pilot, external, destination):
    import pyarrow.parquet as pq
    pilot, external, destination = map(Path, (pilot, external, destination))
    cfg = validate_bank()
    external_manifest, external_lock, roles = audit_external_root(external)
    pilot_manifest = json.loads((pilot / "manifest.json").read_text())
    require(digest(pilot / "manifest.json") == external_manifest["pilot_manifest_sha256"],
            "External comparison refers to a different pilot")
    require(external_manifest["backend"] == pilot_manifest["backend"], "Unmatched comparison engine")
    require(external_manifest["pilot_validation_sha256"] == pilot_manifest["validation_sha256"],
            "External validation reference changed")
    destination.mkdir(parents=True, exist_ok=True)
    # The external manifests and all trace seals have passed before either
    # analyzer opens the locally retained evaluation labels.
    analyze_pilot(pilot, destination / "pilot-audit")
    official = Path("outputs/pinned-gsm8k/train.parquet")
    require(digest(official) == cfg["official_train_sha256"], "Changed official grading source")
    data = pq.read_table(official).to_pylist()
    banks = {role: read_jsonl(BANK / (role + ".jsonl")) for role in roles}
    gold = {}
    for bank in banks.values():
        for q in bank:
            official_row = data[int(q["id"].split(":")[-1])]
            require(q["question"] == official_row["question"], "External question differs from grading source")
            gold[q["id"]] = official_row["answer"].rsplit("####", 1)[1].strip()
    validation_values = {name: values_for_repeats(rows, banks["validation"], gold)
                         for name, rows in roles["validation"].items()}
    validation_correct, _ = arrays(read_jsonl(pilot / "validation.jsonl"), gold)
    target = float(validation_correct[:, :, 2].mean())
    rebuilt = choose_validation({name: v.mean(axis=0) for name, v in validation_values.items()},
                                target, registered()["token_targets"])
    require(all(external_lock[k] == v for k, v in rebuilt.items()), "External lock cannot be reproduced from validation")
    values = {name: values_for_repeats(rows, banks["evaluation"], gold)
              for name, rows in roles["evaluation"].items()}
    pilot_rows = read_jsonl(pilot / "evaluation.jsonl")
    require([r["id"] for r in pilot_rows] == [q["id"] for q in banks["evaluation"]], "Unpaired evaluation roster")
    hidden = np.load(pilot / "evaluation-hidden.npy")
    model = json.loads((pilot / "model.json").read_text())
    pilot_lock = json.loads((pilot / "validation-lock.json").read_text())
    original = policy_values(*arrays(pilot_rows, gold), decisions(model, pilot_rows, hidden)["choices"])
    n = len(pilot_rows)
    bootstrap = np.random.default_rng(20261114).integers(0, n, (2000, n))
    primary = {"voc": original[pilot_lock["primary"]["voc"]],
               "internal_baseline": original[pilot_lock["primary"]["baseline"]],
               "deer": values[external_lock["primary"]]}
    metrics = []
    for name, value in {**primary, **values}.items():
        intervals = np.quantile(value[bootstrap].mean(axis=1), [.025, .975], axis=0).T
        metrics.append(dict(policy=name, accuracy=float(value[:, 0].mean()), full_tokens=float(value[:, 1].mean()),
                            accuracy_low=float(intervals[0, 0]), accuracy_high=float(intervals[0, 1]),
                            tokens_low=float(intervals[1, 0]), tokens_high=float(intervals[1, 1])))
    with (destination / "policy-metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    budgets = []
    for target, recipe in external_lock["frozen_token_recipes"].items():
        item = dict(validation_token_target=int(target), deer_recipe=recipe, means={})
        if recipe is not None:
            deer_value = sum(values[name] * weight for name, weight in recipe)
            item["means"]["deer"] = deer_value.mean(axis=0).tolist()
            for family in ("voc", "baseline"):
                pilot_recipe = pilot_lock["frozen_token_recipes"][family][target]
                if pilot_recipe is not None:
                    candidate = sum(original[name] * weight for name, weight in pilot_recipe)
                    item["means"][family] = candidate.mean(axis=0).tolist()
                    item[family + "_vs_deer"] = comparison(candidate, deer_value, bootstrap)
        budgets.append(item)
    counts = {name: dict(attempted=sum(map(len, rows)), completed=sum(r["completed"] for rep in rows for r in rep),
                        truncated=sum(r["cost"]["final_truncated"] for rep in rows for r in rep),
                        generated_probe_tokens=sum(r["cost"]["trial_answer_tokens"] for rep in rows for r in rep),
                        input_tokens=sum(r["cost"]["input_tokens"] for rep in rows for r in rep))
              for name, rows in roles["evaluation"].items()}
    result = dict(status="complete_real_audited", questions=n, repeats=2, source_sha256=digest(external / "manifest.json"),
                  pilot_sha256=digest(pilot / "manifest.json"), primary_choices=dict(pilot=pilot_lock["primary"],
                  deer=external_lock["primary"]), primary_means={k: v.mean(axis=0).tolist() for k, v in primary.items()},
                  voc_vs_deer=comparison(primary["voc"], primary["deer"], bootstrap),
                  internal_baseline_vs_deer=comparison(primary["internal_baseline"], primary["deer"], bootstrap),
                  frozen_budgets=budgets, external_failures_and_costs=counts,
                  timing_scope="No deployment-speedup estimate: pilot timings acquired counterfactual branches.",
                  interval_scope="Pointwise question-clustered bootstrap; two repeats remain in each question. Pilot-sized evidence.",
                  interpretation="Matched model, initial prompt, engine and final allowance; method-specific trajectories and stopping schedules. All discarded probe outputs counted.")
    write_json(destination / "RESULTS.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--external", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.pilot, args.external, args.output), indent=2))
