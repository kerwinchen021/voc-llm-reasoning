"""Reassess a short answer readout after 128 actual finalization tokens."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import portable_voc

THRESHOLDS = (0., .25, .5, .75, 1., 1.5, 2., 3., 4.)
BATCH_SIZE = 8
ANSWER_CHECKPOINT = 128


def prompt_case(backend, problem, original, _bounded):
    raw = original["raw"]
    answer = raw.get("answer")
    if not answer or len(answer["token_ids"]) <= ANSWER_CHECKPOINT:
        return None
    options = problem.question.rsplit(" Answer choices are ", 1)[1]
    options = options.removesuffix(". Give the numerical value.").split(", ")
    labels = "ABCDEFGHIJ"[:len(options)]
    label_tokens = [backend.encode(f" {letter}") for letter in labels]
    if len(labels) != len(options) or not all(len(t) == 1 for t in label_tokens):
        raise ValueError("Unexpected tokenization of choice labels")
    offered = "\n".join(f"{label}. {option}" for label, option in zip(labels, options, strict=True))
    suffix = backend.encode("\n\nUsing the work already done, give the matching numerical option's letter.\n"
                            + offered + "\nAnswer letter:")
    state = original["original_state"]
    continuation = (raw.get("continuation") or {}).get("token_ids", [])
    if raw["action"] == "STOP":
        prefix = state["prompt"] + state["reasoning"]
    else:
        prefix = raw["intervention_prefix_token_ids"]
        if continuation and prefix[-len(continuation):] != continuation:
            raise ValueError(f"Saved intervention prefix does not match {problem.id}")
    drawn = answer["token_ids"][:ANSWER_CHECKPOINT]
    prompt = prefix + raw["finalization_token_ids"] + drawn + suffix
    paid = len(state["reasoning"]) + len(continuation) + len(drawn)
    return prompt, [t[0] for t in label_tokens], options, paid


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


def run(development, output):
    portable_voc.bridge()
    from stochastic_voc import mmlupro_numeric_control_online as base

    plan = portable_voc.verify_inputs(base.REG, portable_voc.hash_file(base.REG))
    source = base.OUTPUT / "AUDIT.json"
    proof = base.read(source)
    pool = base.read(development / "PLAN.json")
    selected = set(pool["questions"])
    if pool["source_registration_sha256"] != portable_voc.hash_file(base.REG):
        raise ValueError("Development pool uses a different registration")
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "source_audit_sha256": portable_voc.hash_file(source),
        "registered_input_sha256": portable_voc.hash_file(base.REG),
        "code_sha256": portable_voc.hash_file(Path(__file__)),
        "decision": "Using 128 actual finalization tokens, compare a letter readout to resuming the observed Original70 response. Select a margin threshold on question-grouped development folds.",
        "checkpoint": ANSWER_CHECKPOINT, "selected_ids": sorted(selected),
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
                if q not in selected:
                    continue
                record = {
                    "question": q, "seed": seed, "fold": fold(q),
                    "original": base.parent.regrade(a, bank[q]),
                    "bounded": base.parent.regrade(a, bank[q]),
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
    arg.add_argument("development", type=Path)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    run(args.development, args.output)
