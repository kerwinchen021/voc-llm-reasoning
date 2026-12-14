"""Paired development pilot for short finalizations with explicit calculations."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import portable_voc

SEEDS = (103087, 103091)
DEPTHS = (128, 256)
ANSWER_CAP = 256
QUESTION_COUNT = 64
ARMS = ("original70", "original70-examples", *(f"short-{depth}" for depth in DEPTHS))

EXAMPLES = (
    "These unrelated examples show the requested concise solution format.\n"
    "Example 1: Five bags hold twelve beads each. Nine beads are removed. How many remain?\n"
    r"Calculation: 5 times 12 minus 9 equals 51. Final answer: \boxed{51}."
    "\nExample 2: A tank is filled with 18 liters over 3 minutes at a constant rate. "
    "How much enters in 7 minutes?\n"
    r"Calculation: 18 divided by 3 times 7 equals 42. Final answer: \boxed{42}."
    "\nNow solve this different question. Use its own quantities and choices.\n"
)


def compact(backend, pairs, depth, base):
    from voc_baseline.inference import derived_seed

    states = base.LATE.checkpoint(backend, pairs, depth)
    suffix = backend.encode(
        "\nWrite the missing calculation before choosing an option. In two or three short lines, "
        "substitute the quantities and check the calculation. Then give the matching numerical value "
        r"in \boxed{}. "
    )
    sampling = replace(backend.sampling, temperature=.2)
    actions = {}
    for i, (problem, seed) in enumerate(pairs):
        state = states[i]
        native_box = base.choice(problem, base.short.complete_box(state.text))
        generation = None if state.finish_reason == "eos" else (
            base.short.complete_state_input(backend, state) + suffix,
            ANSWER_CAP,
            derived_seed(seed, problem.id, "short-prefix-answer-v1"),
            sampling,
        )
        actions[i] = {"problem": problem, "seed": seed, "state": state, "accepted": native_box,
                      "request": generation, "first": None, "restart": None}

    pending = [row for row in actions.values() if row["request"] is not None]
    replies = backend.generate_to_box([row["request"] for row in pending])
    for row, reply in zip(pending, replies, strict=True):
        row["first"] = asdict(reply)
        row["accepted"] = base.choice(row["problem"], base.short.complete_box(reply.text)) or row["accepted"]

    missing = [row for row in actions.values() if row["accepted"] is None]
    restart_cases = [({"seed": row["seed"]}, row["problem"], [], None) for row in missing]
    restarts = base.rescue(backend, restart_cases, restart=True)
    for row, retry in zip(missing, restarts, strict=True):
        row["restart"] = retry
        row["accepted"] = retry["accepted"]

    records = []
    for row in actions.values():
        tokens = len(row["state"].reasoning) + len((row["first"] or {}).get("token_ids", []))
        tokens += (row["restart"] or {}).get("tokens", 0)
        records.append({
            "problem_id": row["problem"].id, "seed": row["seed"],
            "depth": depth, "correct": base.short.score(row["problem"], row["accepted"] or ""),
            "output_tokens": tokens, "prefix": row["state"].to_dict(),
            "first": row["first"], "restart": row["restart"], "accepted": row["accepted"],
        })
    return records


def evaluate(backend, router, pairs, name, base, meter_type):
    meter = meter_type(backend)
    if name != "original70":
        pairs = [(replace(p, question=EXAMPLES + p.question), seed) for p, seed in pairs]
    start = perf_counter()
    rows = (base.short.original(meter, router, pairs) if name in ("original70", "original70-examples")
            else compact(meter, pairs, int(name.removeprefix("short-")), base))
    wall = perf_counter() - start
    if sum(row["output_tokens"] for row in rows) != meter.generated:
        raise ValueError(f"Model and row generation ledgers differ for {name}")
    return {
        "rows": rows, "correct": sum(row["correct"] for row in rows),
        "generated": meter.generated, "submitted": meter.submitted, "wall": wall,
    }


def main(output):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    source_sha = portable_voc.hash_file(base.REG)
    source = portable_voc.verify_inputs(base.REG, source_sha)
    if set(SEEDS) & set(source["seeds"]):
        raise ValueError("Development pilot reused a source seed")
    ids = sorted(source["ids"], key=lambda q: sha256(f"short-prefix-development-v1|{q}".encode()).digest())
    ids = ids[:QUESTION_COUNT]
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "questions": ids, "seeds": SEEDS, "native_depths": DEPTHS,
        "examples": EXAMPLES, "finalization_limit": ANSWER_CAP, "finalization_cue": "Explicit substitution and calculation before selecting a boxed numerical answer.", "rescue": "direct scratch RESTART after invalid final answer",
        "source_registration_sha256": source_sha,
        "runner_sha256": portable_voc.hash_file(Path(__file__)),
        "scope": "Published v75 math cohort development subset. Each arm is measured anew on this machine, with all calls charged. The matched full examples arm separates the example prompt from shorter generation. This is not an independent confirmation.",
    }
    (output / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    backend, router, bank = base.parent.prior.factory.backend_for(base.REG, source)
    totals = {seed: {name: [0, 0, 0, 0.] for name in ARMS} for seed in SEEDS}
    for start in range(0, len(ids), 8):
        current = ids[start:start + 8]
        for seed in SEEDS:
            pairs = [(bank[q], seed) for q in current]
            ordering = list(ARMS)
            random.Random(derived_seed(seed, ",".join(current), "shorter-prefix-dev")).shuffle(ordering)
            records = {name: evaluate(backend, router, pairs, name, base, RequestLedger) for name in ordering}
            for name, record in records.items():
                for i, key in enumerate(("correct", "generated", "submitted", "wall")):
                    totals[seed][name][i] += record[key]
            batch = output / f"{start // 8:02d}-{seed}.json"
            base.atomic(batch, {"ids": current, "seed": seed, "order": ordering, "arms": records})
            print(f"{start // 8 + 1}/8 batches for seed {seed}", flush=True)
    report = {}
    for seed, arms in totals.items():
        bc, bg, bi, bt = arms["original70"]
        report[seed] = {
            name: {
                "accuracy_pct": 100 * c / QUESTION_COUNT,
                "accuracy_delta_pp": 100 * (c - bc) / QUESTION_COUNT,
                "generated_per_question": g / QUESTION_COUNT,
                "generated_saving_pct": 100 * (1 - g / bg),
                "total_per_question": (g + i) / QUESTION_COUNT,
                "total_saving_pct": 100 * (1 - (g + i) / (bg + bi)),
                "seconds_per_question": t / QUESTION_COUNT,
                "time_saving_pct": 100 * (1 - t / bt),
            }
            for name, (c, g, i, t) in arms.items()
        }
    base.atomic(output / "AUDIT.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
