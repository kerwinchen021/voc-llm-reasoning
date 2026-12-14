"""Freeze the 112-token development hypothesis before running an unused author panel."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_author_blind_fallback import NAME as FALLBACK
from mmlupro_blind_option_fusion import choose, predict
from mmlupro_blind_option_fusion_cross_source import NAME as FUSION, attach_receipts
from mmlupro_blind_option_vectors import NAME as EARLIER, atomic
from mmlupro_legacy_blind_option_vectors import NAME as LEGACY
from mmlupro_option_rank_transfer import fit, source_cases, target_cases
from mmlupro_rank_across_legacy_panels import legacy_cases
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_v60_submitted_audit import read
from stage_mmlu_author_development import NAME as BANK
import portable_voc


NAME = "mmlu-author-dev-blind-fusion-replication"


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    historical, _, dependencies = source_cases(root, tokenizer)
    legacy, _, prior = legacy_cases(root, tokenizer)
    replay, _, latest = target_cases(root, tokenizer)
    dependencies.update(prior | latest)
    archive, extra = (root / panel / "AUDIT.json" for panel in (EARLIER, LEGACY))
    for rows, path in ((historical, archive), (legacy, extra), (replay, archive)):
        attach_receipts(rows, read(path))
    tested = root / FUSION / "AUDIT.json"
    report = read(tested)
    trial = report["experiments"]["112"]
    assert all(row["passes"] for row in trial["target"].values())
    assert report["selected"] != "112" and trial["worst_source_delta_pp"] < 0.
    penalty, weight = trial["penalty"], trial["weight"]
    models = {label: {view: fit(rows, view, penalty) for view in ("first", "112")}
              for label, rows in (("477", historical), ("485", legacy))}
    replay_models = [{**model, "224": fit(rows, "224", penalty),
                      "112_then_224": fit(rows, "112_then_224", penalty)}
                     for model, rows in zip(models.values(), (historical, legacy), strict=True)]
    predictions = [predict(replay, [model] * len(replay), weight) for model in replay_models]
    ensemble = [np.mean(scores, axis=0) for scores in zip(*predictions, strict=True)]
    # All four views share each row's option count, which can vary between questions.
    assert len(ensemble) == len(replay)
    decisions = choose(replay, ensemble, "112", trial["route_at_or_below"])
    actual = {f'{row["id"]}/{row["seed"]}': dict(option=index, output=output, input=submitted, action=action)
              for row, (index, output, submitted, action) in zip(replay, decisions, strict=True)}
    assert actual == trial["target_picks"]
    bank_receipt = root / BANK / "EXPOSURE_AUDIT.json"
    pool = read(bank_receipt)
    bank = bank_receipt.parent / pool["cohort"]
    assert pool["role"] == "development_only" and not pool["model_run"]
    assert portable_voc.hash_file(bank) == pool["cohort_sha256"]
    recent, pilot = (root / name / "cohort.jsonl" for name in (PRIMARY, "mmlu-author-dev-paired-probe"))
    used = {record["id"] for file in (recent, pilot) for record in map(json.loads, file.read_text().splitlines())}
    assert len(used) == 128
    pool = [row for row in map(json.loads, bank.read_text().splitlines())
            if row["source_split"] == "auxiliary_train" and row["id"] not in used]
    ordered = sorted(pool, key=lambda row: sha256(f'{NAME}|{row["id"]}'.encode()).digest())[:96]
    ids = [row["id"] for row in ordered]
    assert len(ids) == len(set(ids)) == 96 and set(ids).isdisjoint(used)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    tasks = folder / "cohort.jsonl"
    roster = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered)
    if tasks.exists():
        assert tasks.read_text() == roster
    else:
        tasks.write_text(roster)
    rule = {source: {view: dict(scale=scale.tolist(), weights=coeff.tolist())
                      for view, (scale, coeff) in views.items()} for source, views in models.items()}
    files = (archive, extra, tested, bank, bank_receipt, recent, pilot, root / FALLBACK / "AUDIT.json")
    dependencies.update({str(path.relative_to(root)): portable_voc.hash_file(path) for path in files})
    seal = dict(rule=rule, route="112", max_raw_rank_margin_for_blind=trial["route_at_or_below"],
        residual_weight=weight, ridge_penalty=penalty, training_states={"477": len(historical), "485": len(legacy)},
        registered_plan_sha256=portable_voc.hash_file(REG),
        plan=dict(seed=list(SEEDS), groups=[ids[i:i+BATCH] for i in range(0,len(ids),BATCH)],
                  comparator=["original70","native432"], candidate="native432_with_blind_112_fusion",
                  scope="Unused MMLU author auxiliary_train development replication. The 112-token hypothesis was "
                        "chosen after inspection of the earlier MMLU development transfer result, and did not "
                        "win the historical leave-source sweep. Neither panel is independent acceptance.",
                  criteria="Each seed improves by at least 0.10 percentage points against Original70 at "
                           "50% or more generated-token reduction. Report submitted tokens and end-to-end time."),
        training_sources=dependencies, roster_sha256=portable_voc.hash_file(tasks), model=portable_voc.MODEL_SHA,
        original=portable_voc.Q_SHA, reproduced_development_decisions=len(actual), model_run=False,
        runner_sha256=portable_voc.hash_file(Path(__file__)))
    saved = folder / "REGISTRATION.json"
    if saved.exists():
        assert read(saved) == seal
    else:
        atomic(saved, seal)
    print(json.dumps(dict(registration_sha256=portable_voc.hash_file(saved),
                          states=len(ids)*len(SEEDS), replay_matches=len(actual), model_run=False)))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
