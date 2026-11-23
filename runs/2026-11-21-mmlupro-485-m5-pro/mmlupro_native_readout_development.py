"""Test one paid native reasoning phase followed by a constrained numeric answer."""

from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


CAPS = (192, 320, 448)


def native_readout(backend, v60, batch, cap, scorer):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    start = perf_counter()
    states = v60.checkpoint(meter, batch, cap)
    cue = backend.encode(
        "\n\nChoose the listed numerical value most supported by the work above. Final answer: "
        + r"\boxed{"
    )
    cases = []
    for (problem, _), state in zip(batch, states, strict=True):
        shown = options(problem.question)
        prompt = v60.short.complete_state_input(backend, state) + cue
        cases.append((prompt, [backend.encode(value + "}") for value in shown], shown, 0))
    results = []
    extra_inputs = 0
    for (problem, seed), state, case, (value, margin, charge) in zip(
        batch, states, cases, scorer(backend, cases), strict=True
    ):
        prompt, choices, _, _ = case
        chosen = r"\boxed{" + value + "}"
        extra_inputs += len(prompt) + len(choices) * (max(map(len, choices)) - 1)
        results.append({
            "problem_id": problem.id, "seed": seed, "accepted": chosen,
            "correct": int(v60.short.score(problem, chosen)), "margin": margin,
            "output_tokens": len(state.reasoning) + charge,
            "ledger": {"native_reasoning": len(state.reasoning), "selected_readout": charge},
            "native_finish": state.finish_reason,
        })
    assert meter.generated == sum(row["ledger"]["native_reasoning"] for row in results)
    return dict(rows=results, generated=sum(row["output_tokens"] for row in results),
                submitted=meter.submitted + extra_inputs, wall=perf_counter() - start)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read, parent
    from voc_baseline.inference import derived_seed

    reference = root / "mmlupro-477-route-confirmation"
    short = root / "mmlupro-477-full-batch-development"
    split = root / "mmlupro-budget-split-development" / "AUDIT.json"
    files = sorted(read(split)["batches"])
    old = read(reference / "AUDIT.json")
    cheap = read(short / "AUDIT.json")
    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG, lock)
    scope = (
        "Reuse 16 label-independent, complete MMLU-Pro development batch groups, each with "
        "both original seeds. No reserved confirmation questions. The prior measured controls "
        "retain the registered group and seed. Wall time from different runs is descriptive."
    )
    frozen = {
        "registration": lock, "runner": portable_voc.hash_file(Path(__file__)),
        "control": portable_voc.hash_file(reference / "AUDIT.json"),
        "short": portable_voc.hash_file(short / "AUDIT.json"),
        "sample": portable_voc.hash_file(split), "files": files, "caps": list(CAPS),
        "scope": scope,
        "hypothesis": "A longer native thought and constrained readout can replace the repetitive "
                      "free-form finalization phase without losing accuracy.",
    }
    out = root / "mmlupro-native-readout-development"
    batches = out / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        assert read(manifest)["protocol"] == frozen
    stats = dict(protocol=frozen, status="running", states=0, errors=0,
                 target=8 * len(files), started=utc())
    atomic(manifest, stats)
    sums = defaultdict(list)
    hashes = {}
    try:
        model, _, bank = v60.gate.backend_for(REG, plan)
        scorer = load_score_module(Path(plan["scorer_path"]))
        for name in files:
            original_file = reference / "batches" / name
            short_file = short / "batches" / name
            assert portable_voc.hash_file(original_file) == old["verified_batches"][name]
            assert portable_voc.hash_file(short_file) == cheap["batch_hashes"][name]
            control, plain = read(original_file), read(short_file)
            ids, seed = control["ids"], control["seed"]
            assert (plain["ids"], plain["seed"]) == (ids, seed) and len(ids) == 8
            problems = [(bank[q], seed) for q in ids]
            path = batches / name
            if not path.exists():
                order = list(CAPS)
                random.Random(derived_seed(seed, name, "native-readout-order")).shuffle(order)
                arms = {str(cap): native_readout(model, v60, problems, cap, scorer) for cap in order}
                atomic(path, dict(ids=ids, seed=seed, arms=arms, order=order))
            block = read(path)
            assert (block["ids"], block["seed"]) == (ids, seed) and set(block["order"]) == set(CAPS)
            hashes[name] = portable_voc.hash_file(path)
            for arm, data in {"original70": control["arms"]["original70"], "v60": plain,
                              **block["arms"]}.items():
                check = []
                for q, row in zip(ids, data["rows"], strict=True):
                    assert (row["problem_id"], row["seed"]) == (q, seed)
                    hit = (parent.regrade(row, bank[q])[0] if arm == "original70" else
                           int(v60.short.score(bank[q], row["accepted"])))
                    assert hit == row["correct"] and row["output_tokens"] == sum(row["ledger"].values())
                    check.append(hit)
                assert data["generated"] == sum(row["output_tokens"] for row in data["rows"])
                sums[seed, arm].append((sum(check), data["generated"], data["submitted"], data["wall"]))
            stats["states"] += len(ids)
            stats["updated"] = utc()
            atomic(manifest, stats)
            print(json.dumps({"states": stats["states"], "target": stats["target"]}), flush=True)
        assert stats["states"] == stats["target"]
    except BaseException as error:
        stats.update(status="interrupted", errors=1, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        stats["updated"] = utc()
        atomic(manifest, stats)

    result = {}
    for seed in SEEDS:
        control = np.array(sums[seed, "original70"])
        n = 8 * len(control)
        orig = control.sum(axis=0)
        draws = np.random.default_rng(103491).integers(len(control), size=(10000, len(control)))
        result[seed] = {}
        for arm in ("original70", "v60", *map(str, CAPS)):
            candidate = np.array(sums[seed, arm])
            total = candidate.sum(axis=0)
            differences = (candidate[draws, 0] - control[draws, 0]).sum(axis=1) * 100 / n
            delta = (total[0] - orig[0]) * 100 / n
            saving = (1 - total[1] / orig[1]) * 100
            result[seed][arm] = dict(
                n=n, correct=int(total[0]), accuracy_pct=100 * total[0] / n,
                accuracy_delta_pp=delta,
                batch_bootstrap_ci95_pp=np.quantile(differences, [.025, .975]).tolist(),
                generated_per_question=total[1] / n, generated_saving_pct=saving,
                total_tokens_per_question=sum(total[1:3]) / n,
                total_saving_pct=(1 - sum(total[1:3]) / sum(orig[1:3])) * 100,
                measured_seconds_per_question=total[3] / n,
                meets_primary=bool(delta >= .10 and saving >= 50),
            )
    atomic(out / "AUDIT.json", dict(by_seed=result, batches=hashes, scope=scope))
    stats.update(status="complete", updated=utc())
    atomic(manifest, stats)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
