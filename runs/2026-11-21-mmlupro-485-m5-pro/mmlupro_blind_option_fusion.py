"""Transfer paid full-option score fusion from MMLU-Pro to MMLU development."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_blind_option_vectors import NAME as VECTORS, atomic
from mmlupro_option_rank_transfer import fit, scores, source_cases, target_cases
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-blind-option-fusion"
VIEWS = ("first", "112", "224", "112_then_224")
PENALTIES = (20., 80.)
WEIGHTS = (0.125, 0.25, 0.5, 1., 2.)
ROUTES = (0.1, 0.25, 0.5, float("inf"))
EXTENSIONS = ("disagree", "uncertain", "always")


def relative(values):
    return (values - np.max(values)) / max(.1, np.std(values))


def vector(profile, count):
    direct = profile["scores"] is None
    if direct:
        return np.column_stack((np.zeros(count), np.zeros(count), np.arange(count) == profile["choice"]))
    positions = np.argsort(np.argsort(-np.asarray(profile["scores"]), kind="stable"), kind="stable")
    return np.column_stack((relative(profile["scores"]), positions / (count - 1), np.zeros(count)))


def attach(case, record):
    count = len(case["count"])
    assert count == len(record["options"])
    early, late = (record["profiles"][cap] for cap in ("112", "224"))
    first = case["features"]["number_shape"]
    early_features, late_features = (vector(profile, count) for profile in (early, late))
    more = record["draft"]["224"]["draft_generated"] - record["draft"]["112"]["draft_generated"]
    assert more >= 0
    if not more:
        assert early == late
    case["features"].update({
        "first": first,
        "112": np.c_[first, early_features],
        "224": np.c_[first, late_features],
        "112_then_224": np.c_[first, early_features, late_features],
    })
    case.update(
        early=early,
        late=late,
        more=more,
        costs={cap: [record["draft"][cap]["draft_generated"] + record["profiles"][cap]["generated"],
                     record["draft"][cap]["draft_submitted"] + record["profiles"][cap]["submitted"]]
               for cap in ("112", "224")},
        extension=[more + late["generated"],
                   record["draft"]["112"]["draft_generated"] + record["draft"]["112"]["draft_submitted"]
                   + late["submitted"]],
    )


def predict(rows, models, weight):
    return [[row["score"] + weight * scores(row, view, model[view]) for view in VIEWS]
            for row, model in zip(rows, models, strict=True)]


def margin(values):
    top = np.sort(values)[-2:]
    return float(top[1] - top[0])


def choose(rows, estimates, strategy, threshold, extension=None):
    for row, (first, early, late, both) in zip(rows, estimates, strict=True):
        first_choice = int(np.argmax(first))
        if strategy == "first" or margin(first) > threshold:
            yield first_choice, 0, 0, "first"
        elif strategy == "224":
            yield int(np.argmax(late)), *row["costs"]["224"], "224"
        else:
            outputs, inputs = row["costs"]["112"]
            continue_solve = strategy == "112_then_224" and row["more"] and (
                extension == "always"
                or (extension == "disagree" and first_choice != row["early"]["choice"])
                or (extension == "uncertain" and margin(early) <= .25))
            if continue_solve:
                additional_outputs, additional_inputs = row["extension"]
                yield int(np.argmax(both)), outputs + additional_outputs, inputs + additional_inputs, "112_then_224"
            else:
                yield int(np.argmax(early)), outputs, inputs, "112"


def outcome(rows, reference, choices):
    counts = {}
    for seed, details in reference.items():
        base, original = details["base"], details["original"]
        corrected = regressed = switches = starts = continuations = third_choices = 0
        generated, submitted = base["generated"], base["submitted"]
        for row, (index, extra_out, extra_in, action) in zip(rows, choices, strict=True):
            if row["seed"] != seed:
                continue
            corrected += int(row["old"] != row["target"] == index)
            regressed += int(index != row["target"] == row["old"])
            switches += int(index != row["old"])
            starts += int(action != "first")
            continuations += int(action == "112_then_224")
            seen = {row["old"]}
            if action in ("112", "112_then_224"):
                seen.add(row["early"]["choice"])
            if action in ("224", "112_then_224"):
                seen.add(row["late"]["choice"])
            third_choices += int(action != "first" and index not in seen)
            # Charge all previously emitted model tokens plus the changed final option.
            generated += extra_out + (row["count"][index] if index != row["old"] else 0)
            submitted += extra_in
        correct = base["correct"] + corrected - regressed
        counts[seed] = dict(n=original["n"], correct=correct, original_correct=original["correct"],
            delta_pp=100*(correct-original["correct"])/original["n"], generated=generated, submitted=submitted,
            generated_saving_pct=100*(1-generated/original["generated"]),
            total_saving_pct=100*(1-(generated+submitted)/(original["generated"]+original["submitted"])),
            starts=starts, continuations=continuations, changed=switches, corrected=corrected,
            regressed=regressed, non_top_choices=third_choices,
            passes=(correct-original["correct"])*1000>=original["n"] and 2*generated<=original["generated"])
    return counts


def fit_transfer(source, source_reference, target, target_reference):
    folds = [int(sha256(row["group"].encode()).hexdigest()[:8], 16) % 5 for row in source]
    question_folds = {}
    for row, fold in zip(source, folds, strict=True):
        assert question_folds.setdefault(row["id"], fold) == fold
    config = [(mode, threshold, extension)
              for mode in VIEWS
              for threshold in ((0.,) if mode == "first" else ROUTES)
              for extension in (EXTENSIONS if mode == "112_then_224" else (None,))]
    best = {}
    for penalty in PENALTIES:
        fits = {f: {view: fit([row for row, fold in zip(source, folds, strict=True) if fold != f], view, penalty)
                    for view in VIEWS} for f in set(folds)}
        for weight in WEIGHTS:
            predictions = predict(source, [fits[f] for f in folds], weight)
            for mode, threshold, extension in config:
                picks = list(choose(source, predictions, mode, threshold, extension))
                summary = outcome(source, source_reference, picks)
                saving = min(row["generated_saving_pct"] for row in summary.values())
                if saving < 50.:
                    continue
                gain = min(row["delta_pp"] for row in summary.values())
                utility = (gain, saving, -sum(row["starts"] for row in summary.values()), -weight)
                if mode not in best or utility > best[mode][0]:
                    best[mode] = (utility, penalty, weight, threshold, extension, summary)
    selected = max(best, key=lambda mode: best[mode][0])
    results = {}
    for mode, (_, penalty, weight, threshold, extension, summary) in best.items():
        models = {view: fit(source, view, penalty) for view in VIEWS}
        predictions = predict(target, [models] * len(target), weight)
        choices = list(choose(target, predictions, mode, threshold, extension))
        results[mode] = dict(penalty=penalty, weight=weight, extension=extension,
            route_at_or_below=threshold if np.isfinite(threshold) else "always", historical_oof=summary,
            transferred=outcome(target, target_reference, choices),
            transfer_choices={f'{row["id"]}/{row["seed"]}': dict(option=index, output=output, input=submitted, action=action)
                              for row, (index, output, submitted, action) in zip(target, choices, strict=True)})
    return selected, results


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    source, source_reference, binding = source_cases(root, tokenizer)
    target, target_reference, target_binding = target_cases(root, tokenizer)
    assert {row["id"] for row in source}.isdisjoint(row["id"] for row in target)
    file = root / VECTORS / "AUDIT.json"
    receipts = read(file)
    assert receipts["states"] == len(source) + len(target) and receipts["errors"] == 0
    assert all(receipts["binding"]["sources"][key] == digest for key, digest in (binding | target_binding).items())
    for row in source + target:
        attach(row, receipts["cases"][f'{row["id"]}/{row["seed"]}'])
    selected, experiments = fit_transfer(source, source_reference, target, target_reference)
    output = root / NAME
    output.mkdir(exist_ok=True)
    atomic(output / "AUDIT.json", dict(selected=selected, experiments=experiments, independent=False,
        sources={**binding, **target_binding, str(file.relative_to(root)): portable_voc.hash_file(file)},
        runner_sha256=portable_voc.hash_file(Path(__file__)), source_states=len(source), transfer_states=len(target),
        scope="The router and option ranker are selected using grouped folds on 477 historical development questions. "
        "The 96-question MMLU development panel supplies the transfer diagnosis. Early continuation gates use "
        "only already-paid early features. Pay all archived generated/decode tokens and both submissions when "
        "continuing, plus any changed final option. No independent test or end-to-end latency measurement."))
    print(json.dumps(dict(selected=selected, experiments={
        name: {key: value for key, value in result.items() if key != "transfer_choices"}
        for name, result in experiments.items()}), indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
