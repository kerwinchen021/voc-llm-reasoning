"""Evaluate short, mechanically checked calculation proposals on paid MathQA."""

from collections import Counter
from dataclasses import asdict, replace
from fractions import Fraction
import json
from pathlib import Path
import random
import re
import sys
from time import perf_counter

import portable_voc

DEPTH = 96
FORMULA_CAP = 96
NUMBER_LINE = re.compile(r"^\s*CALC\s*:\s*([^\n]{1,120})$", re.I | re.M)
FORMULA_CUE = (
    "\nWrite one line beginning with CALC: followed by a single arithmetic expression. "
    "Use only numbers given in the question and standard arithmetic. Do not write the answer option, "
    "variable names, or an equals sign. The expression should compute the answer in the requested units.\nCALC: "
)


def check_formula(problem, text, source):
    from stochastic_voc.verify_grounded_answer import grounded_value
    from stochastic_voc.verify_trace_arithmetic import proven_values
    from voc_controller.state import normalize_math

    candidates = NUMBER_LINE.findall(text)
    if len(candidates) != 1:
        return None
    expr = normalize_math(candidates[0]).strip()
    stem = problem.question.rsplit(" Answer choices are ", 1)[0]
    known = proven_values(stem, "") | {Fraction(0), Fraction(1), Fraction(2), Fraction(100)}
    try:
        result = grounded_value(expr, known)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    answer = source.choice(problem, f"\\boxed{{{result}}}")
    return {"expression": expr, "value": str(result), "accepted": answer} if answer else None


def hybrid(meter, router, pairs, programs, unit, source):
    from voc_baseline.inference import derived_seed

    rows, needing_formula = {}, []
    for i, (q, seed) in enumerate(pairs):
        route, answer = programs[q.id]
        if route == "fallback":
            needing_formula.append(i)
        else:
            rows[i] = dict(problem_id=q.id, seed=seed, route=route, accepted=answer,
                           correct=source.short.score(q, str(answer)), output_tokens=0)
    formula_pairs = [pairs[i] for i in needing_formula]
    if formula_pairs:
        sample = replace(meter.sampling, temperature=.2)
        states = source.LATE.checkpoint(meter, formula_pairs, DEPTH)
        suffix = meter.encode(FORMULA_CUE)
        active = [i for i, state in enumerate(states) if state.finish_reason != "eos"]
        requests = [
            (source.short.complete_state_input(meter, states[i]) + suffix, FORMULA_CAP,
             derived_seed(formula_pairs[i][1], formula_pairs[i][0].id, "checked-formula-answer-v1"), False, sample)
            for i in active
        ]
        generated = dict(zip(active, meter.generate_many(requests), strict=True))
        missing = []
        for p, i in enumerate(needing_formula):
            q, seed = pairs[i]
            made = generated.get(p)
            proof = check_formula(q, "CALC: " + made.text.lstrip(), source) if made else None
            rows[i] = dict(
                problem_id=q.id, seed=seed, route="checked-formula" if proof else "formula-fallback",
                accepted=proof["accepted"] if proof else None,
                correct=bool(proof and source.short.score(q, proof["accepted"])), proof=proof,
                output_tokens=len(states[p].reasoning) + (len(made.token_ids) if made else 0),
                probe_state=states[p].to_dict(), probe_answer=asdict(made) if made else None,
            )
            if not proof:
                missing.append(i)
        fallback_pairs = [pairs[i] for i in missing]
        if fallback_pairs:
            rerun = unit.prior.candidate(meter, None, router, fallback_pairs, programs, "640_cascade")
            for i, record in zip(missing, rerun, strict=True):
                rows[i]["fallback"] = record
                rows[i]["correct"] = record["correct"]
                rows[i]["output_tokens"] += record["output_tokens"]
    return [rows[i] for i in range(len(pairs))]


def main(reference, out):
    portable_voc.bridge()
    from stochastic_voc import mathqa_unit_validation_online as unit
    from stochastic_voc import mmlupro_numeric_control_online as source
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    sha = portable_voc.hash_file(unit.REG)
    plan = portable_voc.verify_inputs(unit.REG, sha)
    archived = json.loads((reference / "PLAN.json").read_text())
    assert archived["source_registry_sha256"] == sha
    ids, seeds = archived["questions"], archived["seeds"]
    programs = unit.routes(plan)["with_units"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "PLAN.json").write_text(json.dumps({
        "questions": ids, "seeds": seeds, "source_registry_sha256": sha,
        "script_sha256": portable_voc.hash_file(Path(__file__)),
        "route": "Frozen unit-template route, then a short formula with CALC prefix already submitted, then full unit-640 fallback.",
        "scope": "Paired development test over already published MathQA questions. Includes the full cost of failed probes. Original70 accuracy/token reference is the recent same-machine pilot; unit-640 and formula are re-run together for time.",
        "depth": DEPTH, "formula_cap": FORMULA_CAP,
    }, indent=2)+"\n")
    backend, router, bank = unit.prior.prior.factory.backend_for(unit.REG, plan)
    totals = {seed: {name: Counter() for name in ("unit-640", "formula")} for seed in seeds}
    for start in range(0, len(ids), 8):
        names = ids[start:start+8]
        for seed in seeds:
            pairs = [(bank[q], seed) for q in names]
            order = ["unit-640", "formula"]
            random.Random(derived_seed(seed, ",".join(names), "checked-formula")).shuffle(order)
            saved = {}
            for arm in order:
                meter = RequestLedger(backend)
                begin = perf_counter()
                rows = (hybrid(meter, router, pairs, programs, unit, source) if arm == "formula"
                        else unit.prior.candidate(meter, None, router, pairs, programs, "640_cascade"))
                elapsed = perf_counter() - begin
                generated = sum(row["output_tokens"] for row in rows)
                assert generated == meter.generated
                record = dict(correct=sum(row["correct"] for row in rows), generated=generated,
                              submitted=meter.submitted, elapsed=elapsed)
                if arm == "formula":
                    record["admitted"] = sum(row["route"] == "checked-formula" for row in rows)
                    record["admitted_correct"] = sum(row["route"] == "checked-formula" and row["correct"] for row in rows)
                totals[seed][arm].update(record)
                saved[arm] = dict(rows=rows, **record)
            unit.write_atomic(out / f"{start//8:02}-{seed}.json", dict(ids=names, seed=seed, order=order, arms=saved))
            print(f"{start//8+1}/{(len(ids)+7)//8} batches for seed {seed}", flush=True)
    old = json.loads((reference / "AUDIT.json").read_text())
    result = {}
    for seed, arms in totals.items():
        orig = old["raw_totals"][str(seed)]["original70"]
        comparator, trial = arms["unit-640"], arms["formula"]
        result[seed] = {
            "accuracy_delta_vs_original_pp": 100 * (trial["correct"] - orig["correct"]) / len(ids),
            "generated_saving_vs_original_pct": 100 * (1-trial["generated"]/orig["generated"]),
            "accuracy_delta_vs_unit_pp": 100 * (trial["correct"]-comparator["correct"])/len(ids),
            "generated_saving_vs_unit_pct": 100 * (1-trial["generated"]/comparator["generated"]),
            "time_saving_vs_unit_pct": 100 * (1-trial["elapsed"]/comparator["elapsed"]),
        }
    payload = {"measured": totals, "paired_development_comparisons": result}
    unit.write_atomic(out / "AUDIT.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
