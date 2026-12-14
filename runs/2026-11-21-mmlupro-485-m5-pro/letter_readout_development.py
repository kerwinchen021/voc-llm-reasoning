"""Development-only numeric choice readout from measured v75 STOP prefixes."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import portable_voc

THRESHOLDS = (0., .25, .5, .75, 1., 1.5, 2., 3., 4.)
BATCH_SIZE = 8


def prompt_case(backend, problem, original, bounded):
    raw = original["raw"]
    if raw["action"] != "STOP" or not raw["answer"]:
        return None
    options = problem.question.rsplit(" Answer choices are ", 1)[1]
    options = options.removesuffix(". Give the numerical value.").split(", ")
    labels = "ABCDEFGHIJ"[:len(options)]
    if len(labels) != len(options) or len(labels) < 2:
        raise ValueError(f"Unexpected option count for {problem.id}")
    label_tokens = [backend.encode(f" {letter}") for letter in labels]
    if not all(len(tokens) == 1 for tokens in label_tokens):
        raise ValueError("Expected single-token answer labels")
    offered = "\n".join(f"{letter}. {option}" for letter, option in zip(labels, options, strict=True))
    suffix = backend.encode(
        "\n\nUse the reasoning above to select the matching numerical option. "
        "Respond with its letter only.\n" + offered + "\nAnswer letter:"
    )
    state = original["original_state"]
    if state["reasoning"] != bounded["original_state"]["reasoning"] or bounded["raw"]["action"] != "STOP":
        raise ValueError(f"Native trace mismatch for {problem.id}")
    prefix = state["prompt"] + state["reasoning"] + raw["finalization_token_ids"] + suffix
    return prefix, [tokens[0] for tokens in label_tokens], options, len(state["reasoning"])


def score_letter_batch(backend, cases):
    import mlx.core as mx

    lengths = [len(case[0]) for case in cases]
    width = max(lengths)
    if width > backend.context_limit:
        raise ValueError("Readout prompt exceeds the source context limit")
    batch = mx.array([case[0] + [0] * (width - len(case[0])) for case in cases])
    net = backend.model
    hidden = net.model(batch)[mx.arange(len(cases)), mx.array(lengths) - 1]
    logits = net.model.embed_tokens.as_linear(hidden) if net.args.tie_word_embeddings else net.lm_head(hidden)
    answers = []
    for i, (_, tokens, options, paid) in enumerate(cases):
        scores = np.asarray(logits[i, mx.array(tokens)].astype(mx.float32))
        ranked = np.argsort(-scores, kind="stable")
        answers.append((options[ranked[0]], float(scores[ranked[0]] - scores[ranked[1]]), paid + 1))
    return answers


def fold(problem_id):
    return int.from_bytes(sha256(("letter-readout-v1|" + problem_id).encode()).digest()[:4], "big") % 5


def metrics(rows, threshold):
    totals = {}
    for seed in sorted({row["seed"] for row in rows}):
        chosen = [row for row in rows if row["seed"] == seed]
        def action(row):
            return row["readout"] if row.get("margin", -1) >= threshold else row["bounded"]
        original_correct = sum(row["original"][0] for row in chosen)
        original_tokens = sum(row["original"][1] for row in chosen)
        candidate_correct = sum(action(row)[0] for row in chosen)
        candidate_tokens = sum(action(row)[1] for row in chosen)
        totals[seed] = {
            "questions": len(chosen), "correct": candidate_correct,
            "accuracy_delta_pp": 100 * (candidate_correct - original_correct) / len(chosen),
            "generated_saving_pct": 100 * (1 - candidate_tokens / original_tokens),
            "generated_tokens": candidate_tokens,
            "original_generated_tokens": original_tokens,
            "readout_selected": sum(row.get("margin", -1) >= threshold for row in chosen),
        }
    return totals


def run(output):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base

    plan = portable_voc.verify_inputs(base.REG, portable_voc.hash_file(base.REG))
    source = base.OUTPUT / "AUDIT.json"
    proof = base.read(source)
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "source_audit_sha256": portable_voc.hash_file(source),
        "registered_input_sha256": portable_voc.hash_file(base.REG),
        "code_sha256": portable_voc.hash_file(Path(__file__)),
        "decision": "Restrict one label readout to the question's options. Fit a shared top-2 margin fallback threshold on four question folds; evaluate on the fifth.",
        "threshold_candidates": [*THRESHOLDS, "use_bounded"],
        "scope": "Published v75 mathematical development data only. Generated-token and accuracy results are a reconstruction from paid routes plus new readouts; measured readout time is a component.",
    }
    (output / "PLAN.json").write_text(json.dumps(settings, indent=2) + "\n")

    backend, _, bank = base.parent.prior.factory.backend_for(base.REG, plan)
    results = []
    readout_seconds = 0.
    with (output / "BLOCKS.jsonl").open("x") as ledger:
        for path, ids, seed in base.batches(plan):
            if portable_voc.hash_file(path) != proof["batch_hashes"][str(path)]:
                raise ValueError(f"v75 batch checksum mismatch: {path}")
            saved = base.read(path)
            rows = []
            cases, pending = [], []
            for q, a, b in zip(ids, saved["arms"]["original70"]["rows"],
                               saved["arms"]["candidate"]["rows"], strict=True):
                if any((row["problem_id"], row["seed"]) != (q, seed) for row in (a, b)):
                    raise ValueError(f"Misaligned v75 state: {q}, {seed}")
                record = {
                    "question": q, "seed": seed, "fold": fold(q),
                    "original": base.parent.regrade(a, bank[q]),
                    "bounded": base.parent.regrade(b, bank[q]),
                }
                rows.append(record)
                case = prompt_case(backend, bank[q], a, b)
                if case:
                    pending.append(record)
                    cases.append(case)
            if len(cases) > BATCH_SIZE:
                raise ValueError("Development batch exceeds the declared size")
            start = perf_counter()
            if cases:
                answers = score_letter_batch(backend, cases)
                readout_seconds += perf_counter() - start
                for row, (choice, margin, tokens), case in zip(pending, answers, cases, strict=True):
                    correct = base.short.score(bank[row["question"]], f"\\boxed{{{choice}}}")
                    row.update(readout=(int(correct), tokens), margin=margin,
                               submitted_readout_tokens=len(case[0]))
            ledger.write(json.dumps({"rows": rows, "readout_seconds": perf_counter() - start}) + "\n")
            ledger.flush()
            results.extend(rows)

    train = [row for row in results if row["fold"] != 0]
    test = [row for row in results if row["fold"] == 0]
    if set(row["question"] for row in train) & set(row["question"] for row in test):
        raise ValueError("Question overlap between development fit and assessment")

    feasible = []
    for threshold in (*THRESHOLDS, float("inf")):
        rows = metrics(train, threshold)
        if all(v["accuracy_delta_pp"] >= 0.10 for v in rows.values()):
            feasible.append((sum(v["generated_tokens"] for v in rows.values()), threshold))
    threshold = min(feasible)[1] if feasible else float("inf")
    summary = {
        "training_found_accuracy_qualified_rule": bool(feasible),
        "frozen_threshold": "use_bounded" if np.isinf(threshold) else threshold,
        "training_metrics": metrics(train, threshold),
        "held_development_metrics": metrics(test, threshold),
        "held_development_bounded_metrics": metrics(test, float("inf")),
        "held_development_all_eligible_readouts": metrics(test, 0.),
        "readout_component_seconds": readout_seconds,
        "readout_submitted_tokens": sum(row.get("submitted_readout_tokens", 0) for row in results),
    }
    (output / "AUDIT.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse

    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("output", type=Path)
    run(arg.parse_args().output)
