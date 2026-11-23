"""Audit pilot rows and bound the best possible mix of its measured policies."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import portable_voc

portable_voc.bridge()
from stochastic_voc import mmlupro_numeric_control_online as source
from voc_baseline.data import load_problems
from voc_controller.pipeline import settings

folder = Path(sys.argv[1])
plan = json.loads((folder / "PLAN.json").read_text())
result = json.loads((folder / "AUDIT.json").read_text())
cfg, _ = settings(source.ROOT / "controller.json")
bank = {p.id: p for p in load_problems(cfg.data)[0]}
observations = defaultdict(dict)
totals = defaultdict(lambda: [0, 0])
for path in sorted(folder.glob("[0-9][0-9]-*.json")):
    block = json.loads(path.read_text())
    seed = block["seed"]
    assert seed in plan["seeds"]
    for arm, batch in block["arms"].items():
        scores = []
        for question, row in zip(block["ids"], batch["rows"], strict=True):
            assert (row["problem_id"], row["seed"]) == (question, seed)
            if arm == "original70":
                correct, tokens = source.parent.regrade(row, bank[question])
            else:
                correct = int(source.short.score(bank[question], row["accepted"] or ""))
                tokens = len(row["prefix"]["reasoning"]) + len((row["first"] or {}).get("token_ids", []))
                if row["restart"]:
                    restart = row["restart"]
                    spent = len(restart["answer"]["token_ids"]) + restart["prefix_tokens"]
                    assert spent == restart["tokens"]
                    tokens += spent
                assert correct == row["correct"] and tokens == row["output_tokens"]
            key = (question, arm)
            assert key not in observations[seed]
            observations[seed][key] = correct, tokens
            scores.append((correct, tokens))
        assert sum(c for c, _ in scores) == batch["correct"]
        assert sum(t for _, t in scores) == batch["generated"]
        totals[seed, arm][0] += batch["correct"]
        totals[seed, arm][1] += batch["generated"]

bounds = {}
for seed, obs in observations.items():
    arms = result[str(seed)]
    n = len(plan["questions"])
    for arm, report in arms.items():
        correct, tokens = totals[seed, arm]
        assert abs(report["accuracy_pct"] - 100 * correct / n) < 1e-9
        assert abs(report["generated_per_question"] - tokens / n) < 1e-9
    assert len(obs) == n * len(arms)
    baseline_correct, baseline_tokens = totals[seed, "original70"]
    cheap_correct = cheap_tokens = 0
    improvements = []
    for q in plan["questions"]:
        q_choices = [obs[q, arm] for arm in arms]
        correct, tokens = min(q_choices, key=lambda p: (p[1], -p[0]))
        cheap_correct += correct
        cheap_tokens += tokens
        good = [t for hit, t in q_choices if hit]
        if not correct and good:
            improvements.append(min(good) - tokens)
    need = max(0, baseline_correct + 1 - cheap_correct)
    floor = cheap_tokens + sum(sorted(improvements)[:need])
    possible = need <= len(improvements)
    bounds[seed] = {
        "states": n,
        "baseline_correct": baseline_correct,
        "cheapest_policy_mixture_correct": cheap_correct,
        "best_savings_at_accuracy_gate_pct": 100 * (1 - floor / baseline_tokens) if possible else None,
        "observed_branch_mixture_can_meet_both_gates": possible and floor <= baseline_tokens / 2,
    }
out = {
    "scope": "Regraded measured pilot. The policy-mix bound uses known correctness and is not deployable or independent evidence.",
    "regraded_outputs": sum(len(v) for v in observations.values()),
    "per_seed_hindsight_bounds": bounds,
}
(folder / "INDEPENDENT_RECHECK.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
