"""Check the frozen fusion route coverage on each sealed author reserve without model inference."""

from collections import Counter
import json
from pathlib import Path
import sys

from freeze_mmlupro_blind_fusion_replication import NAME
from mmlupro_blind_option_vectors import atomic
from mmlupro_prompt_batch_independent_report import projected_paths
from mmlupro_prompt_native_live import choose_entry
from mmlupro_v60_submitted_audit import read
import portable_voc


def run(root):
    reserve = root / "next-author-numeric-reserve"
    plan_file = reserve / "PANEL_PREFLIGHT.json"
    plan = read(plan_file)
    exposure_file = reserve / "EXPOSURE_AUDIT.json"
    assert portable_voc.hash_file(exposure_file) == plan["exposure_sha256"]
    assert plan["model_run"] is False and plan["candidate_registered"] is False
    developer = root / NAME / "REGISTRATION.json"
    frozen = read(developer)
    assert frozen["model"] == portable_voc.MODEL_SHA and frozen["original"] == plan["original70_sha256"]
    assert frozen["plan"]["seed"] == plan["seeds"]
    prior_dir = root / "mmlupro-prompt-batch-independent-fresh"
    prior_file = prior_dir / "REGISTRATION.json"
    prior = read(prior_file)
    weights_file = prior_dir / prior["candidate"]["weights"]
    assert portable_voc.hash_file(weights_file) == prior["artifacts"][prior["candidate"]["weights"]]
    weights = read(weights_file)
    entry = weights["folds"]["0"]["entry"]
    panel_info, checked_ids = {}, set()
    for dataset, definition in plan["panels"].items():
        cohort = (root / definition["cohort"]).resolve()
        assert cohort.parent == reserve
        assert portable_voc.hash_file(cohort) == definition["cohort_sha256"]
        # Labels are discarded at ingestion; routing receives only the question and category.
        fields = ("id","question","category")
        subjects = [{name:row[name] for name in fields} for row in map(json.loads,cohort.read_text().splitlines())]
        ids = {row["id"] for row in subjects}
        assert len(ids) == len(subjects) == definition["questions"] and checked_ids.isdisjoint(ids)
        checked_ids.update(ids)
        appearances, paths, predicted_baseline_cost = Counter(), Counter(), Counter()
        for i, definition_batch in enumerate(definition["schedule"]):
            assert definition_batch["batch"] == i
            positions = definition_batch["offsets"]
            assert 0 < len(positions) <= plan["batch_size"]
            appearances.update(positions)
            batch = [subjects[j] for j in positions]
            planned, forecast = projected_paths(batch,weights)
            live = choose_entry(batch,weights["entry_categories"],entry)
            assert live == planned and set(forecast) == set(live)
            paths.update(live)
            predicted_baseline_cost.update(forecast)
        assert dict(appearances) == dict.fromkeys(range(len(subjects)),1)
        assert sum(paths.values()) == definition["questions"]
        panel_info[dataset] = dict(questions=len(subjects), batches_per_seed=len(definition["schedule"]),
            paired_batches=definition["paired_batches"], path_counts=paths, fusion_replacement_eligible=paths["native_512"],
            entry_forecast_generated_before_432_substitution=predicted_baseline_cost,
            cohort_sha256=definition["cohort_sha256"])
    assert len(checked_ids) == 105
    archive = root / "cuda-blind-fusion-transport" / "FUTURE_RESERVE_PREFLIGHT.json"
    atomic(archive,dict(panels=panel_info,model_run=False,candidate_registered=False,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        binding={str(path.relative_to(root)):portable_voc.hash_file(path)
                 for path in (plan_file,exposure_file,developer,prior_file,weights_file)},
        aim="Validate the unchanged entry router on the exact source-specific batch layout. "
            "Counts describe eligibility for the 432 replacement, before model generation. "
            "Actual truncation, short-solve triggers, correctness, time and cost are unobserved. "
            "These inputs have no bearing on fitted weights or on setting the decision threshold."))
    print(json.dumps({name: {key:info[key] for key in ("questions","fusion_replacement_eligible")}
                     for name,info in panel_info.items()}))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
