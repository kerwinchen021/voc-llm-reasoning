"""Score displayed numeric options with one cached prefix, after a paid answer prefix."""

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
    suffix = backend.encode("\n\nChoose the numerical option supported by the work above. Final answer: " + r"\boxed{")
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
    return prompt, [backend.encode(o + "}") for o in options], options, paid


def score_letter_batch(backend, cases):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    model = backend.model
    output = []
    for prompt, option_tokens, options, paid in cases:
        if not all(option_tokens):
            raise ValueError("Numeric option yields an empty tokenization")
        n = len(options)
        cache = make_prompt_cache(model)
        pref = model.model(mx.array([prompt]), cache=cache)[0, -1]
        head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
        next_scores = head(pref).astype(mx.float32)
        first = next_scores[mx.array([tokens[0] for tokens in option_tokens])] - mx.logsumexp(next_scores)
        total = np.asarray(first).copy()
        suffix_width = max(len(t) for t in option_tokens) - 1
        if suffix_width:
            input_ids = [t[:-1] + [0] * (suffix_width - len(t) + 1) for t in option_tokens]
            forks = []
            for entry in cache:
                if not isinstance(entry, KVCache):
                    raise TypeError("The registered backend requires a standard KVCache")
                k, v, offset = entry.state
                fork = KVCache()
                key_slice = k[:, :, :offset, :]
                value_slice = v[:, :, :offset, :]
                fork.state = (
                    mx.broadcast_to(key_slice, (n, *key_slice.shape[1:])),
                    mx.broadcast_to(value_slice, (n, *value_slice.shape[1:])),
                    offset,
                )
                forks.append(fork)
            hidden = model.model(mx.array(input_ids), cache=forks)
            ri, pj, targets = [], [], []
            for option_idx, tokens in enumerate(option_tokens):
                for index, token in enumerate(tokens[1:]):
                    ri.append(option_idx)
                    pj.append(index)
                    targets.append(token)
            tail = head(hidden[mx.array(ri), mx.array(pj)]).astype(mx.float32)
            extra = tail[mx.arange(len(ri)), mx.array(targets)] - mx.logsumexp(tail, axis=1)
            np.add.at(total, ri, np.asarray(extra))
        normalized = total / np.array([len(tokens) for tokens in option_tokens])
        ordered = np.argsort(-normalized, kind="stable")
        best, second = ordered[:2]
        output.append((options[best], float(normalized[best] - normalized[second]),
                       paid + len(option_tokens[best])))
    return output


def fold(problem_id):
    return int.from_bytes(sha256(("numeric-checkpoint-v1|" + problem_id).encode()).digest()[:4], "big") % 5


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
        "decision": "Using 128 actual finalization tokens, compare a length-normalized numeric likelihood to resuming the observed Original70 response. Select a margin threshold on question-grouped development folds.",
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
                               submitted_readout_tokens=len(case[0])+len(case[1])*(max(map(len, case[1]))-1))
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
