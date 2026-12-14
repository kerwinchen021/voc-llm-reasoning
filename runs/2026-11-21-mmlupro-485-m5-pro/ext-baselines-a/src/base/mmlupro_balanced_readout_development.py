"""Learn a choice readout from two letter assignments and previously paid reasoning."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


LETTERS = "ABCDEFGHIJ"
MARGINS = (0., .5, 1., 1.5, 2., 3., None)
PENALTY = .15
NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+\-]?\d+|[eE][+\-]?\d+)?(?![\w.])")


def label_logits(backend, prompts, letter_tokens):
    import mlx.core as mx

    lengths = [len(prompt) for prompt in prompts]
    width = max(lengths)
    assert width < backend.context_limit
    inputs = mx.array([prompt + [0] * (width - len(prompt)) for prompt in prompts])
    model = backend.model
    hidden = model.model(inputs)[mx.arange(len(prompts)), mx.array(lengths) - 1]
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head
    return np.array(head(hidden)[:, mx.array(letter_tokens)].astype(mx.float32))


def numeric(text):
    from voc_baseline.grading import extract_answer, numeric_value

    try:
        return numeric_value(extract_answer(text) or "")
    except ValueError:
        return None


def numeric_mentions(text):
    from voc_baseline.grading import numeric_value

    values = set()
    for surface in NUMBER.findall(text[-500:]):
        try:
            values.add(numeric_value(surface))
        except ValueError:
            continue
    return values


def variant_features(backend, v60, problems, incumbent, scorer_letters):
    from voc_baseline.grading import numeric_value
    from voc_controller.state import State

    queues = []
    for problem, trace in zip(problems, incumbent, strict=True):
        answer = trace.get("answer")
        if not answer:
            continue
        values = options(problem.question)
        state = State.from_dict(trace["state"])
        answer_ids = answer["token_ids"]
        if answer["finish_reason"] == "eos":
            answer_ids = answer_ids[:-1]
        context = v60.short.complete_state_input(backend, state) + answer_ids
        prompts = []
        for listing in (values, values[::-1]):
            menu = "\n".join(f"{letter}. {value}" for letter, value in zip(LETTERS, listing))
            cue = "\n\nUse the reasoning above. Select the numerical option that follows.\n"
            prompts.append(context + backend.encode(cue + menu + "\nAnswer letter:"))
        queues.append((problem, trace, state, values, prompts))
    if not queues:
        return {}, 0.

    forward, reverse = zip(*(row[-1] for row in queues), strict=True)
    start = perf_counter()
    first = label_logits(backend, forward, scorer_letters)
    second = label_logits(backend, reverse, scorer_letters)
    duration = perf_counter() - start
    result = {}
    for index, (problem, trace, state, options_, prompts) in enumerate(queues):
        n = len(options_)
        canonical = [numeric_value(value) for value in options_]
        current = numeric(trace["accepted"])
        unconstrained = numeric(trace["v60_before_readout"])
        mentions = numeric_mentions(trace["answer"]["text"])
        thought = numeric_mentions(state.text)
        a, b = first[index, :n], second[index, :n][::-1]
        a, b = a - a.mean(), b - b.mean()
        exact_gold = canonical.index(numeric_value(problem.answer))
        signals = []
        hits, outputs = [], []
        for j, (value, shown) in enumerate(zip(canonical, options_, strict=True)):
            if unconstrained is None:
                close = 0.
            else:
                scale = max(abs(unconstrained), abs(value))
                close = max(0., 1. - float(abs(unconstrained - value) / scale)) if scale else 1.
            signals.append([float((a[j] + b[j]) / 2), -float(abs(a[j] - b[j])), value == current,
                            value == unconstrained, close, value in mentions, value in thought])
            hits.append(int(v60.short.score(problem, r"\boxed{" + shown + "}")))
            outputs.append(len(backend.encode(shown + "}")))
        assert hits[exact_gold] == 1
        result[problem.id] = dict(signals=signals, hits=hits, outputs=outputs,
                                  readout_inputs=sum(map(len, prompts)), exact_gold=exact_gold)
    return result, duration


def fit(observations, test):
    width = max(len(row["choice"]["signals"]) for row in (*observations, *test))
    columns = len(observations[0]["choice"]["signals"][0])

    def matrices(rows):
        x = np.zeros((len(rows), width, columns), dtype=np.float64)
        y = np.zeros((len(rows), width), dtype=np.float64)
        mask = np.zeros_like(y, dtype=bool)
        for i, row in enumerate(rows):
            values = np.array(row["choice"]["signals"])
            k = len(values)
            x[i, :k] = values - values.mean(axis=0)
            y[i, row["choice"]["exact_gold"]] = 1.
            mask[i, :k] = True
        return x, y, mask

    x, y, known = matrices(observations)
    scale = np.maximum(x[known].std(axis=0), .25)
    x /= scale

    def objective(weights):
        scores = x @ weights
        masked = np.where(known, scores, -np.inf)
        logz = logsumexp(masked, axis=1)
        probabilities = np.exp(masked - logz[:, None])
        loss = np.mean(logz - (y * scores).sum(axis=1)) + PENALTY * np.dot(weights, weights) / 2
        gradient = np.einsum("ij,ijk->k", probabilities - y, x) / len(x) + PENALTY * weights
        return loss, gradient

    solved = minimize(objective, np.zeros(columns), jac=True, method="L-BFGS-B")
    assert solved.success, solved.message
    evaluation, _, allowed = matrices(test)
    scores = np.where(allowed, evaluation @ (solved.x / scale), -np.inf)
    ranked = np.argsort(-scores, axis=1, kind="stable")
    pairs = np.take_along_axis(scores, ranked[:, :2], axis=1)
    return dict(zip(((row["q"], row["seed"]) for row in test),
                    zip(ranked[:, 0].tolist(), (pairs[:, 0] - pairs[:, 1]).tolist()), strict=True))


def effects(blocks, choices, margins, readout_paid=True):
    by_seed = defaultdict(lambda: np.zeros(10, dtype=np.float64))
    for batch in blocks:
        seed = batch["seed"]
        stats = by_seed[seed]
        stats[5:7] += (batch["original_submitted"], batch["v60_submitted"])
        for row in batch["rows"]:
            stats[:5] += (1, row["original"][0], row["v60"][0], row["original"][1], row["v60"][1])
            choice = row.get("choice")
            minimum = margins[batch["fold"]] if isinstance(margins, dict) else margins
            prediction = choices.get((row["q"], seed))
            if not choice or not prediction:
                continue
            if readout_paid:
                stats[7] += choice["readout_inputs"]
            index, margin = prediction
            if minimum is not None and margin >= minimum:
                stats[8] += choice["hits"][index] - row["v60"][0]
                stats[9] += choice["outputs"][index]
    summary = {}
    for seed in SEEDS:
        n, original_hit, short_hit, gen0, gen1, input0, input1, extra_input, delta, extra_output = by_seed[seed]
        summary[seed] = dict(
            n=int(n), correct=int(short_hit + delta), accuracy_delta_pp=100 * (short_hit + delta - original_hit) / n,
            delta_vs_v60_pp=100 * delta / n, generated_saving_pct=100 * (1 - (gen1 + extra_output) / gen0),
            total_saving_pct=100 * (1 - (gen1 + extra_output + input1 + extra_input) / (gen0 + input0)),
            generation_per_question=(gen1 + extra_output) / n,
            submitted_readout_tokens=int(extra_input), output_readout_tokens=int(extra_output),
        )
    return summary


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read

    source = root / "mmlupro-477-full-batch-development"
    control = root / "mmlupro-477-route-confirmation"
    source_audit, control_audit = read(source / "AUDIT.json"), read(control / "AUDIT.json")
    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG, lock)
    out = root / "mmlupro-balanced-readout-development"
    (out / "batches").mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    protocol = {
        "registration": lock, "runner": portable_voc.hash_file(Path(__file__)),
        "source": portable_voc.hash_file(source / "AUDIT.json"),
        "control": portable_voc.hash_file(control / "AUDIT.json"),
        "margin_grid": list(MARGINS), "ranker_l2": PENALTY,
        "scope": "Development on the same 477 physically paid v60 and Original70 traces. Complete physical "
                 "batch groups, including both seeds, stay in a single fold. All two-letter readout inputs "
                 "and any selected answer outputs are charged in addition to v60. Archived and new "
                 "windows do not measure combined policy wall time.",
    }
    if manifest.exists():
        assert read(manifest)["protocol"] == protocol
    state = dict(protocol=protocol, status="running", started=utc(), states=0, target=954, errors=0)
    atomic(manifest, state)
    blocks, hashes = [], {}
    try:
        backend, _, bank = v60.gate.backend_for(REG, plan)
        labels = [backend.encode(" " + letter) for letter in LETTERS]
        assert all(len(token) == 1 for token in labels)
        for name, digest in sorted(source_audit["batch_hashes"].items()):
            old, new = control / "batches" / name, source / "batches" / name
            assert portable_voc.hash_file(old) == control_audit["verified_batches"][name]
            assert portable_voc.hash_file(new) == digest
            original, short = read(old), read(new)
            assert (original["ids"], original["seed"]) == (short["ids"], short["seed"])
            seed = short["seed"]
            group = name.split("-", 1)[0]
            fold = int(sha256(("balanced-readout-v1|" + group).encode()).hexdigest()[:8], 16) % 5
            path = out / "batches" / name
            if not path.exists():
                problems = [bank[q] for q in short["ids"]]
                alternative, duration = variant_features(backend, v60, problems, short["rows"],
                                                          [token[0] for token in labels])
                original_arm = original["arms"]["original70"]
                observations = []
                for q, a, b in zip(short["ids"], original_arm["rows"], short["rows"], strict=True):
                    assert (a["problem_id"], a["seed"]) == (b["problem_id"], b["seed"]) == (q, seed)
                    observations.append(dict(q=q, seed=seed, fold=fold, choice=alternative.get(q),
                                             original=[a["correct"], a["output_tokens"]],
                                             v60=[b["correct"], b["output_tokens"]]))
                atomic(path, dict(seed=seed, fold=fold, rows=observations,
                                  original_submitted=original_arm["submitted"],
                                  v60_submitted=short["submitted"], readout_component_seconds=duration))
            record = read(path)
            assert (record["seed"], record["fold"], [r["q"] for r in record["rows"]]) == (seed, fold, short["ids"])
            blocks.append(record)
            hashes[name] = portable_voc.hash_file(path)
            state.update(states=state["states"] + len(record["rows"]), updated=utc())
            atomic(manifest, state)
            print(json.dumps({"states": state["states"], "target": state["target"]}), flush=True)
        assert state["states"] == 954
        usable = [row for block in blocks for row in block["rows"] if row["choice"]]
        joined, selected = {}, {}
        for fold in range(5):
            training = [row for row in usable if row["fold"] != fold]
            testing = [row for row in usable if row["fold"] == fold]
            inner_predictions = {}
            for inner in range(5):
                if inner != fold:
                    inner_predictions.update(fit([row for row in training if row["fold"] != inner],
                                                 [row for row in training if row["fold"] == inner]))
            score = []
            for index, margin in enumerate(MARGINS):
                measured = effects([batch for batch in blocks if batch["fold"] != fold], inner_predictions, margin)
                saving = min(v["generated_saving_pct"] for v in measured.values())
                if saving >= 50:
                    score.append((min(v["accuracy_delta_pp"] for v in measured.values()), -index, margin))
            selected[fold] = max(score)[-1] if score else None
            joined.update(fit(training, testing))
        final = effects(blocks, joined, selected)
        audit = dict(scope=protocol["scope"], selected_margins_by_fold=selected, nested=final,
                     incumbent=effects(blocks, {}, None, readout_paid=False),
                     diagnostic={str(margin): effects(blocks, joined, margin) for margin in MARGINS},
                     readout_component_seconds=sum(batch["readout_component_seconds"] for batch in blocks),
                     batches=hashes)
        atomic(out / "AUDIT.json", audit)
        state.update(status="complete")
    except BaseException as error:
        state.update(status="interrupted", errors=1, error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["updated"] = utc()
        atomic(manifest, state)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
