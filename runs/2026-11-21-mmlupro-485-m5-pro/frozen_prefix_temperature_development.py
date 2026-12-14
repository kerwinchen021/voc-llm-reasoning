"""Pair two finalization temperatures on identical paid reasoning prefixes."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import json
import random
import sys

import portable_voc

TEMPERATURES = (0., .3)
CAP = 256


def input_for(row):
    s, raw = row["original_state"], row["raw"]
    continuation = (raw.get("continuation") or {}).get("token_ids", [])
    if raw["action"] == "STOP":
        prefix = s["prompt"] + s["reasoning"]
    else:
        prefix = raw["intervention_prefix_token_ids"]
        if continuation:
            assert prefix[-len(continuation):] == continuation
    return prefix + raw["finalization_token_ids"], len(s["reasoning"])+len(continuation)


def run_arm(meter, base, pairs, baseline, temperature):
    from voc_baseline.inference import derived_seed
    from voc_controller.state import verification

    sample = replace(meter.sampling, temperature=temperature)
    needs = []
    requests = []
    results = list(baseline)
    for i, ((q, seed), row) in enumerate(zip(pairs, baseline, strict=True)):
        if not row["raw"]["answer"]:
            continue
        prompt, native = input_for(row)
        needs.append((i, q, seed, prompt, native))
        requests.append((prompt, CAP, derived_seed(seed, q.id, "finalization-temperature-dev-v1"), sample))
    generations = meter.generate_to_box(requests)
    verifies = []
    restarts = []
    for (i, q, seed, prompt, native), answer in zip(needs, generations, strict=True):
        accepted = base.choice(q, base.short.complete_box(answer.text))
        native_input = baseline[i]["input_tokens_submitted"] - len(prompt)
        assert native_input > 0
        row = dict(problem_id=q.id, seed=seed, native_tokens=native, native_input=native_input,
                   finalization=asdict(answer), accepted=accepted, verify=None, restart=None,
                   output_tokens=native+len(answer.token_ids), correct=base.short.score(q, accepted or ""))
        results[i] = row
        if accepted:
            continue
        check = verification(answer.text)
        case = (row, q, prompt + answer.token_ids, check)
        (verifies if answer.finish_reason == "length" else restarts).append(case)
    for case, branch in zip(verifies, base.rescue(meter, verifies), strict=True):
        row, q, _, _ = case
        row["verify"] = branch
        row["output_tokens"] += branch["tokens"]
        row["accepted"] = branch["accepted"]
        row["correct"] = branch["correct"]
        if branch["accepted"] is None:
            restarts.append(case)
    for case, branch in zip(restarts, base.rescue(meter, restarts, restart=True), strict=True):
        row, q, _, _ = case
        row["restart"] = branch
        row["output_tokens"] += branch["tokens"]
        row["accepted"] = branch["accepted"]
        row["correct"] = branch["correct"]
    shared = sum(row["native_tokens"] if "native_tokens" in row else row["output_tokens"] for row in results)
    assert shared+meter.generated == sum(row["output_tokens"] for row in results)
    return results


def main(pool, out):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    reg = portable_voc.hash_file(base.REG)
    plan = portable_voc.verify_inputs(base.REG, reg)
    audit = base.read(base.OUTPUT / "AUDIT.json")
    selection = json.loads((pool / "PLAN.json").read_text())
    assert selection["source_registration_sha256"] == reg
    ids = set(selection["questions"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "PLAN.json").write_text(json.dumps({
        "source_registration_sha256": reg, "questions": sorted(ids), "seeds": plan["seeds"],
        "temperatures": TEMPERATURES, "cap": CAP, "code_sha256": portable_voc.hash_file(Path(__file__)),
        "scope": "Development using exact paid native prompts with two new finalizations on the same prefix. Counts all generated and submitted tokens, including reused native work as if paid once; measures only new finalization component time.",
    }, indent=2) + "\n")
    backend, _, bank = base.parent.prior.factory.backend_for(base.REG, plan)
    totals = {seed: {str(t): Counter() for t in TEMPERATURES} for seed in plan["seeds"]}
    for index, (path, questions, seed) in enumerate(base.batches(plan)):
        assert portable_voc.hash_file(path) == audit["batch_hashes"][str(path)]
        rows = base.read(path)["arms"]["original70"]["rows"]
        original = [r for r, q in zip(rows, questions, strict=True) if q in ids]
        if not original:
            continue
        pairs = [(bank[r["problem_id"]], seed) for r in original]
        order = list(TEMPERATURES)
        random.Random(derived_seed(seed, ",".join(q.id for q, _ in pairs), "temperature-order")).shuffle(order)
        block = {}
        for t in order:
            meter = RequestLedger(backend)
            start = perf_counter()
            rows = run_arm(meter, base, pairs, original, t)
            seconds = perf_counter() - start
            carried_input = sum(r["native_input"] if "native_input" in r else r["input_tokens_submitted"] for r in rows)
            record = dict(questions=len(rows), correct=sum(r["correct"] for r in rows),
                           original_correct=sum(r["correct"] for r in original),
                           generated=sum(r["output_tokens"] for r in rows),
                           original_generated=sum(r["output_tokens"] for r in original),
                           submitted=meter.submitted + carried_input,
                           original_submitted=sum(r["input_tokens_submitted"] for r in original),
                           new_component_seconds=seconds)
            block[str(t)] = dict(rows=rows, **record)
            totals[seed][str(t)].update(record)
        base.atomic(out / f"{index:03}-{seed}.json", dict(ids=[q.id for q, _ in pairs], seed=seed, arms=block))
        if index % 12 == 0:
            print(f"Verified original batch {index+1}/150", flush=True)

    summary = {}
    for seed, arms in totals.items():
        summary[seed] = {}
        for name, c in arms.items():
            assert c["questions"] == len(ids)
            summary[seed][name] = {
                "accuracy_delta_pp": 100*(c["correct"]-c["original_correct"])/c["questions"],
                "generated_saving_pct": 100*(1-c["generated"]/c["original_generated"]),
                "total_saving_pct": 100*(1-(c["generated"]+c["submitted"])/(c["original_generated"]+c["original_submitted"])),
            }
    base.atomic(out / "AUDIT.json", {"raw_totals": totals, "comparisons": summary})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
