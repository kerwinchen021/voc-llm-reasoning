"""Development pilot for short independent paths and conditional tie-breaking."""

from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import portable_voc

DEPTH = 96
FINAL_CAP = 96
JUDGE_CAP = 96
CUES = (
    "Identify the relation that determines the answer before substituting the numbers.",
    "Use an independent calculation and check the scale of the result.",
    "Try solving from the given constraints or testing the choices directly.",
)


def path(backend, base, pairs, index):
    from voc_baseline.inference import derived_seed

    suffix = backend.encode(
        "\nWork out the remaining arithmetic briefly. End with a boxed numerical option.\n"
    )
    guided = [
        (replace(problem, question=problem.question + "\n" + CUES[index]),
         derived_seed(seed, problem.id, f"progressive-vote-native-{index}"))
        for problem, seed in pairs
    ]
    states = base.LATE.checkpoint(backend, guided, DEPTH)
    needed, requests = [], []
    answers = []
    sampling = replace(backend.sampling, temperature=.35)
    for i, ((q, seed), state) in enumerate(zip(pairs, states, strict=True)):
        answers.append(dict(reasoning=state.to_dict(), final=None,
                            accepted=base.choice(q, base.short.complete_box(state.text)),
                            output_tokens=len(state.reasoning)))
        if state.finish_reason != "eos":
            needed.append(i)
            requests.append((base.short.complete_state_input(backend, state) + suffix, FINAL_CAP,
                             derived_seed(seed, q.id, f"progressive-vote-answer-{index}"), sampling))
    for i, reply in zip(needed, backend.generate_to_box(requests), strict=True):
        row = answers[i]
        row["final"] = asdict(reply)
        row["output_tokens"] += len(reply.token_ids)
        opt = base.choice(pairs[i][0], base.short.complete_box(reply.text))
        row["accepted"] = opt or row["accepted"]
    return answers


def select(backend, base, pairs):
    from voc_baseline.inference import derived_seed
    from voc_baseline.inference import Generation

    first = path(backend, base, pairs, 0)
    second = path(backend, base, pairs, 1)
    choices = [[a, b] for a, b in zip(first, second, strict=True)]
    unresolved = [i for i, (a, b) in enumerate(choices)
                  if a["accepted"] is None or a["accepted"] != b["accepted"]]
    for i, branch in zip(unresolved, path(backend, base, [pairs[i] for i in unresolved], 2), strict=True):
        choices[i].append(branch)
    decisions = []
    ambiguous, requests = [], []
    sampling = replace(backend.sampling, temperature=.2)
    closed = backend.finalization_suffix(Generation([], "", "length", 0.))
    for i, ((q, seed), group) in enumerate(zip(pairs, choices, strict=True)):
        votes = Counter(x["accepted"] for x in group if x["accepted"] is not None)
        leader, count = votes.most_common(1)[0] if votes else (None, 0)
        decisions.append(dict(accepted=leader, paths=group, judge=None,
                              output_tokens=sum(p["output_tokens"] for p in group)))
        if count < 2:
            summaries = []
            for j, item in enumerate(group):
                if item["accepted"] is None:
                    continue
                reasoning = item["reasoning"]["reasoning"][-64:]
                snippet = backend.tokenizer.decode(reasoning, skip_special_tokens=True)
                summaries.append(f"Proposal {j+1}: {snippet}\nChosen value: {item['accepted']}")
            context = "\nReview the candidate calculations and select the correct numerical option.\n" + "\n".join(summaries)
            prompt = backend.prepare(q.question) + closed + backend.encode(context)
            requests.append((prompt, JUDGE_CAP, derived_seed(seed, q.id, "progressive-vote-judge"), sampling))
            ambiguous.append(i)
    for i, reply in zip(ambiguous, backend.generate_to_box(requests), strict=True):
        row = decisions[i]
        row["judge"] = asdict(reply)
        row["output_tokens"] += len(reply.token_ids)
        opt = base.choice(pairs[i][0], base.short.complete_box(reply.text))
        row["accepted"] = opt or row["accepted"]
    for (q, seed), row in zip(pairs, decisions, strict=True):
        row.update(problem_id=q.id, seed=seed, correct=base.short.score(q, row["accepted"] or ""))
    return decisions


def main(pilot, output):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    source_hash = portable_voc.hash_file(base.REG)
    source = portable_voc.verify_inputs(base.REG, source_hash)
    previous = json.loads((pilot / "PLAN.json").read_text())
    ids, seeds = previous["questions"], previous["seeds"]
    assert previous["source_registration_sha256"] == source_hash
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "questions": ids, "seeds": seeds, "source_sha256": source_hash,
        "pilot_plan_sha256": portable_voc.hash_file(pilot / "PLAN.json"),
        "script_sha256": portable_voc.hash_file(Path(__file__)), "depth": DEPTH,
        "completion_cap": FINAL_CAP, "judge_cap": JUDGE_CAP, "cues": CUES,
        "policy": "Take two independent short paths. Use a third on disagreement or invalidity and a short judge if no legal choice gets two votes.",
        "scope": "Existing v75 development questions; every model call counted. Re-run Original70 in the same process and randomize policy order by batch.",
    }
    (output / "PLAN.json").write_text(json.dumps(plan, indent=2) + "\n")
    backend, router, bank = base.parent.prior.factory.backend_for(base.REG, source)
    names = ("original70", "vote")
    totals = {s: {n: Counter() for n in names} for s in seeds}
    for offset in range(0, len(ids), 8):
        current = ids[offset:offset + 8]
        for seed in seeds:
            pairs = [(bank[q], seed) for q in current]
            order = list(names)
            random.Random(derived_seed(seed, ",".join(current), "progressive-vote")).shuffle(order)
            block = {}
            for name in order:
                meter = RequestLedger(backend)
                start = perf_counter()
                rows = (base.short.original(meter, router, pairs) if name == "original70"
                        else select(meter, base, pairs))
                seconds = perf_counter() - start
                generated = sum(x["output_tokens"] for x in rows)
                assert generated == meter.generated
                values = dict(correct=sum(x["correct"] for x in rows), generated=generated,
                              submitted=meter.submitted, calls=meter.calls, seconds=seconds)
                if name == "vote":
                    values.update(used_third=sum(len(x["paths"]) == 3 for x in rows),
                                  used_judge=sum(x["judge"] is not None for x in rows))
                totals[seed][name].update(values)
                block[name] = dict(rows=rows, **values)
            target = output / f"{offset // 8:02d}-{seed}.json"
            base.atomic(target, dict(ids=current, seed=seed, order=order, arms=block))
            print(f"{offset // 8 + 1}/{(len(ids)+7)//8} batches for seed {seed}", flush=True)

    n = len(ids)
    contrasts = {}
    for seed, arms in totals.items():
        a, b = arms["original70"], arms["vote"]
        contrasts[seed] = {
            "accuracy_delta_pp": 100 * (b["correct"] - a["correct"]) / n,
            "generated_saving_pct": 100 * (1 - b["generated"] / a["generated"]),
            "total_saving_pct": 100 * (1 - (b["generated"] + b["submitted"]) / (a["generated"] + a["submitted"])),
            "time_saving_pct": 100 * (1 - b["seconds"] / a["seconds"]),
        }
    result = {"states_per_seed": n, "totals": totals, "contrasts": contrasts}
    base.atomic(output / "AUDIT.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
