"""Cross-fit a small-error numerical projection on the saved v60 final answers."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mmlupro_route_confirmation import REG, SEEDS, options
from voc_baseline.grading import extract_answer, grade_answer, numeric_value


RELATIVE_LIMITS = (.001, .005, .01, .03, .1, .25)
SEPARATION_LIMITS = (.10, .25, .50)


def projection(problem, row, tokenizer):
    """Return a uniquely nearest offered scalar when the emitted answer is numeric."""
    if not row.get("late_readout"):
        return None
    surface = extract_answer(row["v60_before_readout"])
    if surface is None:
        return None
    try:
        raw = numeric_value(surface)
    except ValueError:
        return None
    candidates = [(text, numeric_value(text)) for text in options(problem["question"])]
    ranked = sorted(candidates, key=lambda option: abs(raw - option[1]))
    text, value = ranked[0]
    distance, runner_up = abs(raw - value), abs(raw - ranked[1][1])
    if distance >= runner_up:
        return None
    scale = max(abs(raw), abs(value))
    chosen = r"\boxed{" + text + "}"
    result = grade_answer(chosen, problem["answer"], problem["grader"])
    return {
        "relative_error": float(distance / scale) if scale else 0.,
        "nearest_ratio": float(distance / runner_up),
        "correct": int(result.correct),
        "charge": len(tokenizer.encode(text + "}", add_special_tokens=False).ids),
    }


def assess(rows, rules):
    metrics = {}
    for seed in SEEDS:
        values = defaultdict(int)
        for row in rows:
            if row["seed"] != seed:
                continue
            resolve = rules[row["fold"]] if isinstance(rules, dict) else rules
            decision = row["projection"]
            applied = bool(resolve and decision and decision["relative_error"] <= resolve[0]
                           and decision["nearest_ratio"] <= resolve[1])
            old = row["source"]
            original = row["reference"]
            generated = old["output_tokens"]
            submitted = row["submitted_replaced"]
            correct = old["correct"]
            if applied:
                generated += decision["charge"] - old["late_readout"]["selected_output_charge"]
                submitted = 0
                correct = decision["correct"]
            values["n"] += 1
            values["original_correct"] += original["correct"]
            values["v60_correct"] += old["correct"]
            values["correct"] += correct
            values["original_generated"] += original["output_tokens"]
            values["v60_generated"] += old["output_tokens"]
            values["generated"] += generated
            values["avoided_readout_inputs"] += row["submitted_replaced"] - submitted
            values["interceptions"] += applied
            if applied:
                values["recovered"] += correct > old["correct"]
                values["lost"] += correct < old["correct"]
        n = values["n"]
        metrics[seed] = dict(
            values, delta_pp_vs_original70=(values["correct"] - values["original_correct"]) * 100 / n,
            delta_pp_vs_v60=(values["correct"] - values["v60_correct"]) * 100 / n,
            generated_saving_pct=100 * (1 - values["generated"] / values["original_generated"]),
            generated_per_question=values["generated"] / n,
        )
    return metrics


def run(root):
    reference = root / "mmlupro-477-route-confirmation"
    source = root / "mmlupro-477-full-batch-development"
    old = json.loads((reference / "AUDIT.json").read_text())
    audited = json.loads((source / "AUDIT.json").read_text())
    cohort = {
        row["id"]: row
        for row in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())
    }
    tokenizer = Tokenizer.from_file("work/p12-qwen-fp16/tokenizer.json")
    rows = []
    for name, digest in sorted(audited["batch_hashes"].items()):
        base_path, short_path = reference / "batches" / name, source / "batches" / name
        assert sha256(base_path.read_bytes()).hexdigest() == old["verified_batches"][name]
        assert sha256(short_path.read_bytes()).hexdigest() == digest
        baseline, short = json.loads(base_path.read_text()), json.loads(short_path.read_text())
        assert (baseline["ids"], baseline["seed"]) == (short["ids"], short["seed"])
        for q, post, control in zip(short["ids"], short["rows"],
                                    baseline["arms"]["original70"]["rows"], strict=True):
            seed = short["seed"]
            assert (post["problem_id"], post["seed"]) == (control["problem_id"], control["seed"]) == (q, seed)
            if post.get("late_readout"):
                charged = len(tokenizer.encode(post["late_readout"]["result"][len(r"\boxed{"):],
                                              add_special_tokens=False).ids)
                assert charged == post["late_readout"]["selected_output_charge"]
            fold = int(sha256(("numeric-projection-v1|" + q).encode()).hexdigest()[:8], 16) % 5
            value = projection(cohort[q], post, tokenizer)
            rows.append(dict(q=q, seed=seed, fold=fold, projection=value, source=post, reference=control,
                             submitted_replaced=(post.get("late_readout") or {}).get("submitted", 0)))
    assert len({(r["q"], r["seed"]) for r in rows}) == len(rows) == 954

    pairs = [None, *((l, s) for l in RELATIVE_LIMITS for s in SEPARATION_LIMITS)]
    by_fold = {}
    for fold in range(5):
        train = [row for row in rows if row["fold"] != fold]
        choices = []
        for order, rule in enumerate(pairs):
            effects = assess(train, rule)
            min_saving = min(v["generated_saving_pct"] for v in effects.values())
            if min_saving >= 50:
                choices.append((min(v["delta_pp_vs_original70"] for v in effects.values()), -order, rule))
        by_fold[fold] = max(choices)[-1] if choices else None
    result = {
        "scope": "Development replay on 477 paired questions. Both seeds stay in the same question fold. "
                 "No new generation. A projection replaces only an already executed numerical readout, "
                 "charges the selected output length, and avoids only that readout's submitted inputs. "
                 "No estimate of new whole-policy wall time.",
        "source_audit_sha256": sha256((source/"AUDIT.json").read_bytes()).hexdigest(),
        "reference_audit_sha256": sha256((reference/"AUDIT.json").read_bytes()).hexdigest(),
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "selected_by_question_fold": by_fold,
        "nested": assess(rows, by_fold),
        "incumbent": assess(rows, None),
        "diagnostics": {str(rule): assess(rows, rule) for rule in pairs},
    }
    out = root / "mmlupro-numeric-projection-development"
    out.mkdir(exist_ok=True)
    audit = out / "AUDIT.json"
    tmp = audit.with_suffix(".next")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(audit)
    print(json.dumps({k: result[k] for k in ("selected_by_question_fold", "nested", "incumbent")}, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
