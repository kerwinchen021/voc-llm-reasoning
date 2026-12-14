"""Measure fixed unit-program admission with a different fallback policy."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import portable_voc

SEEDS = (103127, 103141)
N = 64
ARMS = ("original70", "unit-640", "unit-short-192", "unit-short-384")


def combine(backend, pairs, frozen, depth):
    from deeper_prefix_development import compact
    from stochastic_voc import mmlupro_numeric_control_online as base

    picked = {}
    missing = []
    for i, (q, seed) in enumerate(pairs):
        route, answer = frozen[q.id]
        if route == "fallback":
            missing.append(i)
        else:
            picked[i] = {
                "problem_id": q.id, "seed": seed, "route": route, "accepted": str(answer),
                "correct": base.short.score(q, str(answer)), "output_tokens": 0,
            }
    if missing:
        model = compact(backend, [pairs[i] for i in missing], depth, base)
        for i, record in zip(missing, model, strict=True):
            picked[i] = dict(record, route="compact-fallback")
    return [picked[i] for i in range(len(pairs))]


def main(out):
    portable_voc.bridge()
    from stochastic_voc import mathqa_unit_validation_online as unit
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    source_sha = portable_voc.hash_file(unit.REG)
    plan = portable_voc.verify_inputs(unit.REG, source_sha)
    assert set(SEEDS).isdisjoint(plan["seeds"])
    start = perf_counter()
    routed = unit.routes(plan)
    programs = routed["with_units"]
    load_seconds = perf_counter() - start
    questions = sorted(plan["ids"], key=lambda q: sha256(f"unit-compact-dev-v1|{q}".encode()).digest())[:N]
    out.mkdir(parents=True, exist_ok=False)
    registration = {
        "source_registry_sha256": source_sha, "seeds": SEEDS, "questions": questions,
        "admitted_without_model": sum(programs[q][0] != "fallback" for q in questions),
        "arms": ARMS, "original70_sha256": plan["original"]["sha256"],
        "source_script_sha256": portable_voc.hash_file(Path(__file__)),
        "compact_implementation_sha256": portable_voc.hash_file(Path(__file__).with_name("deeper_prefix_development.py")),
        "cached_route_load_seconds": load_seconds,
        "scope": "New paired live development runs on a hash-selected published v72 subset. All arithmetic admissions are frozen. Online time uses the cached routing table; build and original lookup costs are accounted separately.",
    }
    (out / "PLAN.json").write_text(json.dumps(registration, indent=2) + "\n")
    prior = unit.prior
    backend, router, bank = prior.prior.factory.backend_for(unit.REG, plan)
    counts = {s: {a: Counter() for a in ARMS} for s in SEEDS}
    for i in range(0, len(questions), 8):
        ids = questions[i:i+8]
        for seed in SEEDS:
            pairs = [(bank[q], seed) for q in ids]
            order = list(ARMS)
            random.Random(derived_seed(seed, ",".join(ids), "unit-compact-dev")).shuffle(order)
            block = {}
            for arm in order:
                meter = RequestLedger(backend)
                start = perf_counter()
                if arm == "original70":
                    rows = prior.prior.short.original(meter, router, pairs)
                elif arm == "unit-640":
                    rows = prior.candidate(meter, None, router, pairs, programs, plan["policy"][0])
                else:
                    rows = combine(meter, pairs, programs, int(arm.rsplit("-", 1)[1]))
                elapsed = perf_counter() - start
                assert meter.generated == sum(r["output_tokens"] for r in rows)
                metrics = dict(correct=sum(r["correct"] for r in rows), elapsed=elapsed,
                               generated=meter.generated, submitted=meter.submitted, calls=meter.calls)
                counts[seed][arm].update(metrics)
                block[arm] = dict(rows=rows, **metrics)
            unit.write_atomic(out / f"{i//8:02}-{seed}.json", dict(seed=seed, ids=ids, order=order, arms=block))
            print(f"{i//8+1}/{(N+7)//8} batches for seed {seed}", flush=True)
    results = {}
    for seed, arms in counts.items():
        a = arms["original70"]
        results[seed] = {
            name: {
                "accuracy_pct": 100 * b["correct"] / N,
                "accuracy_delta_pp": 100 * (b["correct"] - a["correct"]) / N,
                "generated_per_question": b["generated"] / N,
                "generated_saving_pct": 100 * (1 - b["generated"] / a["generated"]),
                "total_per_question": (b["submitted"] + b["generated"]) / N,
                "elapsed_per_question": b["elapsed"] / N,
            }
            for name, b in arms.items()
        }
    unit.write_atomic(out / "AUDIT.json", {"raw_totals": counts, "metrics": results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
