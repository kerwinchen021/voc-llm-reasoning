"""Bind the future holdout schedule and produce a label-free prompt projection."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_panel_preflight import ARMS
from mmlupro_route_confirmation import BATCH, SEEDS, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.data import Problem
import portable_voc


NAME = "mmlu-blind-fusion-holdout-protocol"
PROMPT_FIELDS = ("id", "question", "category")
# A valid numeric placeholder keeps legacy graders operational without disclosing a target.
PLACEHOLDER = "9876543210987654321"


def prompts(source):
    return [{key:row[key] for key in PROMPT_FIELDS}
            for row in map(json.loads, source.read_text().splitlines())]


def blinded(row):
    if set(row) != set(PROMPT_FIELDS) or PLACEHOLDER in options(row["question"]):
        raise ValueError(f"Unexpected fields or placeholder option in {row.get('id')}")
    return Problem(row["id"], row["question"], PLACEHOLDER, "numeric_v2")


def run(root):
    source = root / "next-author-numeric-reserve"
    preflight_file = source / "PANEL_PREFLIGHT.json"
    preflight = read(preflight_file)
    exposure_file = source / "EXPOSURE_AUDIT.json"
    assert portable_voc.hash_file(exposure_file) == preflight["exposure_sha256"]
    assert preflight["model_run"] is False and preflight["candidate_registered"] is False
    assert (preflight["seeds"],preflight["arms"],preflight["batch_size"]) == (list(SEEDS),list(ARMS),BATCH)
    output = root / NAME
    output.mkdir(exist_ok=True)
    panel_seals, seen_ids = {}, set()
    for name, panel in preflight["panels"].items():
        roster = (root / panel["cohort"]).resolve()
        assert roster.parent == source and portable_voc.hash_file(roster) == panel["cohort_sha256"]
        rows = prompts(roster)
        ids = {blinded(row).id for row in rows}
        assert len(ids) == len(rows) == panel["questions"] and seen_ids.isdisjoint(ids)
        seen_ids.update(ids)
        counts = [Counter() for _ in SEEDS]
        visited = []
        for i, group in enumerate(panel["schedule"]):
            assert i == group["batch"] and 0 < len(group["offsets"]) <= BATCH
            visited.extend(group["offsets"])
            for seed, count in zip(SEEDS, counts, strict=True):
                order = group["order_by_seed"][str(seed)]
                assert set(order) == set(ARMS) and len(order) == len(ARMS)
                count[group["stratum"]] += 1 if order[0] == ARMS[0] else -1
        assert sorted(visited) == list(range(len(rows))) and all(abs(value)<=1 for count in counts for value in count.values())
        payload = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows).encode()
        filename = name + ".prompts.jsonl"
        path = output / filename
        if path.exists():
            assert path.read_bytes() == payload
        else:
            path.write_bytes(payload)
        panel_seals[name] = dict(questions=len(rows), file=filename, prompts_sha256=sha256(payload).hexdigest(),
                                roster=panel["cohort"], roster_sha256=panel["cohort_sha256"],
                                schedule=panel["schedule"], paired_batches=panel["paired_batches"])
    assert len(seen_ids) == 105 and sum(p["paired_batches"] for p in panel_seals.values()) == 28
    sealed = dict(model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,seeds=list(SEEDS),arms=list(ARMS),
        total_states=len(seen_ids)*len(SEEDS),total_outputs=len(seen_ids)*len(SEEDS)*len(ARMS),
        candidate_registered=False,model_run=False,panels=panel_seals,
        references=dict(preflight_sha256=portable_voc.hash_file(preflight_file),
                        exposure_sha256=portable_voc.hash_file(exposure_file)),
        criteria=dict(accuracy_delta_min_pp=.10, generated_saving_min_pct=50),
        scope="Prospective design. The remote worker receives prompts and a fixed unrelated numeric placeholder. "
              "Labels remain in the source rosters for local grading after receipt collection. Compare "
              "within source and seed, preserve original paired batches, and report descriptive paired intervals. "
              "No candidate is released and no model is run by this step.",
        runner_sha256=portable_voc.hash_file(Path(__file__)))
    receipt = output / "PROTOCOL.json"
    if receipt.exists():
        assert read(receipt) == sealed
    else:
        atomic(receipt,sealed)
    print(json.dumps(dict(questions=len(seen_ids),states=sealed["total_states"],outputs=sealed["total_outputs"],
                          protocol_sha256=portable_voc.hash_file(receipt))))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
