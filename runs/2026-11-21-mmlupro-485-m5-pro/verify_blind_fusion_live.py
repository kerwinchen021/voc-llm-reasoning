"""Verify live routing, generation, and charges on an archived full native batch."""

import json
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_fusion_live import native_fusion
from mmlupro_blind_option_fusion_cross_source import NAME as REPLAY
from mmlupro_blind_option_vectors import atomic
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from freeze_mmlupro_blind_fusion_replication import NAME as REGISTERED
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def verify(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60

    registration = root / REGISTERED / "REGISTRATION.json"
    source = root / PRIMARY / "AUDIT.json"
    analysis = root / REPLAY / "AUDIT.json"
    expected = read(analysis)["experiments"]["112"]["target_picks"]
    base = read(source)
    roster = source.parent / "cohort.jsonl"
    assert portable_voc.hash_file(roster) == base["binding"]["roster_sha256"]
    groups = []
    for name, digest in base["batches"].items():
        previous = checked_receipt(source.parent / "batches" / name, digest)
        rows = [row for row in previous["arms"]["native432"]["rows"] if row["executed_path"] == "native_replacement_432"]
        seed = previous["seed"]
        if any(expected.get(f'{row["id"]}/{seed}', {}).get("action") == "112" for row in rows):
            prior = previous["arms"]["native432"]["policy_paths"]["native_replacement_432"]
            groups.append((prior["seconds"], name, seed, rows, prior))
    _, name, seed, rows, prior = min(groups, key=lambda group: (group[0], group[1]))
    seal = root / "mmlupro-prompt-batch-independent-fresh" / "REGISTRATION.json"
    proof = read(seal)
    scorer_file = seal.parent / proof["scorer"]
    assert portable_voc.hash_file(scorer_file) == proof["artifacts"][proof["scorer"]]
    scorer = load_score_module(scorer_file)
    models = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    backend,q,_ = v60.gate.backend_for(REG, models)
    assert q.sha256 == portable_voc.Q_SHA
    bank, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(roster)))
    indexed = {item.id: item for item in bank}
    pairs = [(indexed[row["id"]],seed) for row in rows]
    result = native_fusion(backend, q, v60, models, scorer, pairs, BlindFusion(read(registration)))
    output = inputs = routes = 0
    for old, new in zip(rows, result["rows"], strict=True):
        assert (old["id"],old["seed"]) == (new["id"],new["seed"])
        record = new["fusion"]
        if record is None:
            assert old["raw_readout"] is None and old["answer"] == new["answer"]
            continue
        key = f'{old["id"]}/{seed}'
        target = expected[key]
        initial = record["initial"]
        assert record["options"][initial["choice"]] == old["raw_readout"]["value"]
        assert initial["generated"] == old["raw_readout"]["generated"]
        assert initial["submitted"] == old["raw_readout"]["submitted"]
        assert (record["short"] is not None) == (target["action"] == "112")
        assert record["chosen"] == target["option"]
        if record["short"] is not None:
            second = record["short"]
            assert second["generated"]+second["draft_generated"] == target["output"]
            assert second["submitted"]+second["draft_submitted"] == target["input"]
            routes += 1
        output += target["output"]+record["final_generated"]
        inputs += target["input"]
    assert routes >= 1 and result["decode_requests"] == prior["decode_requests"]+routes
    assert result["generated"] == prior["generated"]+output
    assert result["submitted"] == prior["submitted"]+inputs
    audit = dict(registration_sha256=portable_voc.hash_file(registration),
                 archive_sha256=portable_voc.hash_file(source), replay_sha256=portable_voc.hash_file(analysis),
                 batch=name, seed=seed, checked=len(rows), independent=False, blind_starts=routes, result=result,
                 archived_generated=prior["generated"], archived_submitted=prior["submitted"], errors=0)
    atomic(registration.parent / "LIVE_SMOKE.json", audit)
    print(json.dumps(dict(states=len(rows), starts=routes, generated=result["generated"],
                          submitted=result["submitted"], seconds=result["seconds"])))


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
