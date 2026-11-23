"""Select an answer from the already-paid native trace and option reads on SciQ."""
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from tokenizers import Tokenizer

import portable_voc
from combine_native_rotation_evidence import centered
from fit_sciq_short_purchase import SEEDS, folds
from fuse_short_entry_answers import aligned
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer

NUMBER = re.compile(r"(?<![\w.])[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w]|\.\d)")


def decimal_value(s):
    try:
        return Decimal(s.replace(",", "").replace("−", "-"))
    except InvalidOperation:
        return None


def features(e, tokenizer):
    native = e["native"]
    state = native["state"]
    values = options(state["question"])
    text = tokenizer.decode(state["reasoning"], skip_special_tokens=True)
    mentions = [(decimal_value(m.group()), m.end()) for m in NUMBER.finditer(text)]
    support = []
    for v in values:
        value = decimal_value(v)
        locations = [position for number, position in mentions if value is not None and number == value]
        support.append([min(4, len(locations)) / 4, locations[-1] / max(1, len(text)) if locations else 0.])
    numeric = centered(native["readout"]["scores"])
    letters = aligned(e["entry"])
    first = values.index(e["value"]) if "value" in e else e["i"]
    return first, np.column_stack([np.eye(4)[first], numeric, letters, support])


def examples(root):
    f = root / "short-option-rotation-development"
    src = f / "mmlu-transfer/science-training/sciq"
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    roster = {q["id"]: q for q in map(json.loads, (src / "train.jsonl").read_text().splitlines())}

    def row(e, q, seed, control=None):
        base, x = features(e, tokenizer)
        labels = [grade_answer(r"\boxed{" + v + "}", q["answer"], q["grader"]).correct for v in options(q["question"])]
        assert sum(labels) == 1
        return dict(id=q["id"], seed=seed, base=base, x=x, gold=int(np.argmax(labels)),
                    gen=e["gen"], total=e["total"], control=control)

    train, target = [], []
    for n, h in read(src / "paired/AUDIT.json")["receipts"].items():
        batch = checked_batch(src / n, h)
        for k, e in batch["arms"]["early"]["rows"].items():
            train.append(row(e, roster[k], e["native"]["seed"]))

    batches = prepare(root)[0]["ARC-Challenge"]
    for n, h in read(f / "live-complete/AUDIT.json")["receipts"].items():
        for e, (q, _, ctrl) in zip(checked_batch(f / n, h)["rows"], batches[Path(n).name], strict=True):
            assert q["id"] == e["id"] == ctrl["problem_id"]
            target.append(row(e, q, e["seed"], [int(ctrl["correct"]), ctrl["output_tokens"],
                                                ctrl["output_tokens"] + ctrl["input_tokens_submitted"]]))
    assert len(train) == 120 and len(target) == 46
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in target)
    return train, target


def train_weights(rows, columns):
    x = np.array([r["x"][:, :columns] for r in rows])
    y = np.array([r["gold"] for r in rows])
    def loss(weights):
        scores = x @ weights
        ix = np.arange(len(y))
        value = np.mean(logsumexp(scores, axis=1) - scores[ix, y]) + .05 * (weights @ weights)
        residual = softmax(scores, axis=1)
        residual[ix, y] -= 1
        gradient = np.einsum("ni,nif->f", residual, x) / len(y) + .1 * weights
        return value, gradient
    fit = minimize(loss, np.zeros(columns), jac=True, method="L-BFGS-B")
    assert fit.success
    return fit.x


def select(rows, weights):
    return [int(np.argmax(r["x"][:, :len(weights)] @ weights)) for r in rows]


def stats(rows, choices):
    report = {}
    for seed in SEEDS:
        pairs = [(r, i) for r, i in zip(rows, choices, strict=True) if r["seed"] == seed]
        report[seed] = dict(n=len(pairs), correct=sum(i == r["gold"] for r, i in pairs),
            early=sum(r["base"] == r["gold"] for r, _ in pairs), changed=sum(i != r["base"] for r, i in pairs),
            fixed=sum(i == r["gold"] != r["base"] for r, i in pairs), spoiled=sum(r["base"] == r["gold"] != i for r, i in pairs),
            gen=sum(r["gen"] for r, _ in pairs), total=sum(r["total"] for r, _ in pairs))
        if all(r["control"] is not None for r, _ in pairs):
            c = np.sum([r["control"] for r, _ in pairs], axis=0).tolist()
            report[seed].update(original=c[0], original_gen=c[1], original_total=c[2])
    return report


def run(root):
    train, target = examples(root)
    fold = folds(train, 5)
    candidates = {"early": 0, "scores": 3, "scores_and_trace": 5}
    cv = {}
    for name, columns in candidates.items():
        choices = [r["base"] for r in train]
        if columns:
            for j in range(5):
                fit = [r for r in train if fold[r["id"]] != j]
                ix = [i for i, r in enumerate(train) if fold[r["id"]] == j]
                for i, answer in zip(ix, select([train[i] for i in ix], train_weights(fit, columns)), strict=True):
                    choices[i] = answer
        cv[name] = stats(train, choices)
    def rank(name):
        both = cv[name].values()
        return min(v["correct"] - v["early"] for v in both), sum(v["correct"] for v in both), -candidates[name]
    winner = max(candidates, key=rank)
    coefficients = train_weights(train, candidates[winner]) if candidates[winner] else np.array([])
    choices = select(target, coefficients) if len(coefficients) else [r["base"] for r in target]
    p = root / "short-option-rotation-development/mmlu-transfer"
    result = dict(independent=False, runner=hash_file(Path(__file__)), source=hash_file(p / "science-training/sciq/paired/AUDIT.json"),
        target=hash_file(p.parent / "live-complete/AUDIT.json"), grouped_folds=fold, source_cv=cv, selected=winner,
        coefficients=coefficients.tolist(), by_seed=stats(target, choices), wall_seconds=None,
        decisions={f"{r['id']}/{r['seed']}": [r["base"], i, r["gold"]] for r, i in zip(target, choices, strict=True)},
        scope="SciQ source-only five-fold grouped choice among unchanged early, calibrated native and letter scores, or additionally literal numeric mention frequency and last location in the generated pre-decision trace. All targets are exposed ARC development. Counts replay the same paid calls. Composite timing not measured.")
    atomic(p / "SCIENCE_TRACE_READOUT.json", result)
    print(winner, cv, result["by_seed"])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
