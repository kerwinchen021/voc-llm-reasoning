"""Acquire one short-answer branch per published v75 development state."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import portable_voc

N = 224
DEPTH = 128


def main(pilot, out):
    portable_voc.bridge()
    from guided_prefix_development import compact
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    root = base.REG
    lock = portable_voc.hash_file(root)
    plan = portable_voc.verify_inputs(root, lock)
    source = base.read(base.OUTPUT / "AUDIT.json")
    excluded = set(json.loads((pilot / "PLAN.json").read_text())["questions"])
    candidates = sorted(
        set(plan["ids"]) - excluded,
        key=lambda q: sha256(f"expanded-short-128-development|{q}".encode()).digest(),
    )
    ids = candidates[:N]
    assert len(ids) == N and N % 8 == 0
    refs = {}
    for path, questions, seed in base.batches(plan):
        assert portable_voc.hash_file(path) == source["batch_hashes"][str(path)]
        rows = base.read(path)["arms"]["original70"]["rows"]
        for q, row in zip(questions, rows, strict=True):
            assert (q, seed) == (row["problem_id"], row["seed"])
            refs[q, seed] = row

    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "questions": ids, "seeds": plan["seeds"], "source_registration_sha256": lock,
        "excluded_earlier_pilot_questions": sorted(excluded),
        "code_sha256": portable_voc.hash_file(Path(__file__)),
        "compact_code_sha256": portable_voc.hash_file(Path(__file__).with_name("guided_prefix_development.py")),
        "method": "Guided 128-token native prefix then capped compact answer; direct scratch RESTART on invalidity.",
        "scope": "New compact branches compared to paid v75 outputs on the same question and seed. Timing recorded for new calls only. This pool is for training and grouped development assessment, not independent confirmation.",
    }
    (out / "PLAN.json").write_text(json.dumps(metadata, indent=2) + "\n")
    backend, _, bank = base.parent.prior.factory.backend_for(root, plan)
    for i in range(0, len(ids), 8):
        batch_ids = ids[i:i+8]
        for seed in plan["seeds"]:
            pairs = [(bank[q], seed) for q in batch_ids]
            original = [refs[q, seed] for q in batch_ids]
            for q, row in zip(batch_ids, original, strict=True):
                base.parent.regrade(row, bank[q])
            meter = RequestLedger(backend)
            start = perf_counter()
            improved = compact(meter, pairs, DEPTH, base)
            seconds = perf_counter() - start
            assert sum(x["output_tokens"] for x in improved) == meter.generated
            base.atomic(out / f"{i//8:02}-{seed}.json", {
                "ids": batch_ids, "seed": seed, "registration": portable_voc.hash_file(out / "PLAN.json"),
                "arms": {
                    "original70": {"rows": original},
                    "short-128": {"rows": improved, "generated": meter.generated,
                                  "submitted": meter.submitted, "seconds": seconds, "calls": meter.calls}
                },
            })
            print(f"{i//8+1}/{N//8} batches for seed {seed}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
