"""Select one starting solver before any generation using only question features."""

from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_mid_resume_routing import NAME as MID, append_mid
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import archived_rows, cost, historical
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-prompt-native-switch-development"
LABELS = ("native_512_with_continuation", "blind_112", "blind_224")
SHORT_CAPS = (112, 224)
PRICES = (0., .000025, .00005, .0001, .0002, .0004, .0008, .0016, .0032, .0064, .0128)
PLANNING_SAVINGS = (50, 52, 54, 56, 58)
SWITCH_MARGINS = (0., .025, .05, .075, .10, .15, .25, .5)
PAIRED_RISK_WEIGHTS = (0., .10, .25, .5)


def load(root, continuation=None):
    raw_path = root / RAW / "ACQUISITION.json"
    sources, _, keys, initial, values, _ = load_raw_panel(root, read(raw_path))
    design, raw, records, legal, original, folds, seeds = values
    labels, records, allowed = append_mid(root, keys, initial, records, legal)
    for i, label in enumerate(labels[1:], 1):
        if int(label.rsplit("_", 1)[-1]) > 320:
            allowed[:, i] = False
    roster = REG.with_name("cohort477.jsonl")
    capped, categories = add_categories(raw, keys, roster)
    uncapped, _ = add_categories(design, keys, roster)
    source = root / MID / "AUDIT.json"
    expected = read(source)["results"]["up_to_320"]["result"]
    trace, outer = {}, {}
    baseline = evaluate(design, capped, records, allowed, original, folds, seeds, None,
        continuation_penalties=PENALTIES, joint_continuation_predictor=continuation_risks(records, labels),
        restart_panel=(uncapped, records, allowed), restart_predictor=separate_risks(records[:, 0, 0], True),
        restart_penalties=PENALTIES, actions=(*labels, *INDEPENDENT), continuation_labels=labels,
        replay_trace=trace, split_policy=outer)
    assert json.loads(json.dumps(baseline)) == expected
    if continuation is not None:
        continuation.update(policies=outer, design=capped, labels=labels, allowed=allowed,
                            uncapped_width=uncapped.shape[1],
                            categories=categories, trace=trace["continuation"])
    layout = tuple(map(int, np.unique(folds)))
    for fold in layout:
        selected = outer["choose"](tuple(f for f in layout if f != fold), (fold,))
        assert np.array_equal(selected, trace["combined"][folds == fold])
    sources[str(source.relative_to(root))] = portable_voc.hash_file(source)
    control, stamps = historical(root)
    sources.update(stamps)
    _, questions, _, batches = controls(root, "477")
    first_path = root / "mmlupro-477-full-batch-development" / "AUDIT.json"
    first = read(first_path)
    sources[str(first_path.relative_to(root))] = portable_voc.hash_file(first_path)
    tokenizer_file = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    exact = {}
    for name, ids, seed, short, _, _ in batches:
        for qid, receipt in zip(ids, archived_rows(root, control, first, name, ids, seed, short), strict=True):
            key = qid, seed
            assert key not in exact
            exact[key] = [cost(receipt, cap, questions[qid], tokenizer)[:3] for cap in SHORT_CAPS]
    assert set(exact) == set(keys)
    blind = np.asarray([exact[key] for key in keys])
    return (keys, original, folds, seeds, records, blind, outer["choose"], trace["combined"],
            questions, sources)


def decisions(data):
    keys, original, folds, seeds, records, blind, native, baseline, questions, _ = data
    index = np.arange(len(keys))
    groups = tuple(map(int, np.unique(folds)))
    seed_values = sorted(set(seeds))
    # Each row's pre-generation design depends on its question only, including
    # the numeric options. The hash representation never consults gold labels.
    x = np.asarray([features(questions[qid]) for qid, _ in keys])
    text = [stem(questions[qid]["question"]) for qid, _ in keys]
    tokens = HashingVectorizer(n_features=8192, ngram_range=(1, 2), stop_words="english",
                               alternate_sign=False).transform(text)
    text_kernel = (tokens @ tokens.T).toarray()
    positions = {key: i for i, key in enumerate(keys)}
    partner = np.asarray([positions[qid, next(s for s in seed_values if s != seed)] for qid, seed in keys])

    @lru_cache(maxsize=None)
    def rows(kept):
        return index[np.isin(folds, kept)]

    @lru_cache(maxsize=None)
    def native_train(train):
        result = np.zeros(len(keys), dtype=int)
        for fold in train:
            rest = tuple(x for x in train if x != fold)
            result[rows((fold,))] = native(rest, (fold,))
        return result

    @lru_cache(maxsize=None)
    def forecast(train, test, mode):
        training, held = rows(train), rows(test)
        chosen = native_train(train)
        native_cost = records[training, chosen[training], :2]
        response = blind[training, :, :2] - native_cost[:, None, :]
        partner_rows = partner[training]
        assert np.isin(partner_rows, training).all()
        other_native = records[partner_rows, chosen[partner_rows], 0]
        loses = (response[:, :, 0] < 0) | (blind[partner_rows, :, 0] < other_native[:, None])
        response = np.concatenate((response, loses[:, :, None]), axis=2)
        response = response.reshape(len(training), -1)
        if mode == "numeric_ridge":
            prediction = fit_ridge(x[training], x[held], response, 80.)
        else:
            loc, scale = x[training].mean(axis=0), np.maximum(x[training].std(axis=0), 1e-7)
            a = np.clip((x[training] - loc) / scale, -6., 6.)
            b = np.clip((x[held] - loc) / scale, -6., 6.)
            k_train = text_kernel[np.ix_(training, training)] + a @ a.T / a.shape[1]
            k_test = text_kernel[np.ix_(held, training)] + b @ a.T / a.shape[1]
            average = response.mean(axis=0)
            k_train[np.diag_indices_from(k_train)] += 4.
            prediction = k_test @ solve(k_train, response - average, assume_a="pos") + average
        return prediction.reshape(len(held), len(SHORT_CAPS), 3)

    def switch(train, test, mode, price, margin, penalize_risk):
        if mode == "native_only":
            return np.zeros(len(rows(test)), dtype=int)
        x = forecast(train, test, mode)
        utility = x[:, :, 0] - price * x[:, :, 1] - margin - penalize_risk * np.clip(x[:, :, 2], 0., 1.)
        return np.argmax(np.c_[np.zeros(len(x)), utility], axis=1)

    def stats(idx, action, native_choice):
        ledger = np.column_stack((records[idx, native_choice][:, None], blind[idx]))
        chosen = ledger[np.arange(len(idx)), action]
        result = {}
        for seed in seed_values:
            part = seeds[idx] == seed
            right, g, submitted = map(int, chosen[part].sum(axis=0))
            old, bg, bt = map(int, original[idx[part]].sum(axis=0))
            n = int(part.sum())
            result[int(seed)] = dict(n=n, correct=right, original_correct=old, delta_pp=100 * (right - old) / n,
                generated=g, submitted=submitted, generated_saving_pct=100 * (1 - g / bg),
                total_saving_pct=100 * (1 - (g + submitted) / bt),
                passes=1000 * (right - old) >= n and 2 * g <= bg,
                actions=dict(zip(LABELS, np.bincount(action[part], minlength=len(LABELS)).tolist(), strict=True)))
        return result

    @lru_cache(maxsize=None)
    def calibration(training):
        training_rows = rows(training)
        nested_native = native_train(training)[training_rows]
        collection = []
        configurations = [("native_only", 0., 0., 0.)]
        configurations.extend(product(("numeric_ridge", "text_and_numeric"), PRICES, SWITCH_MARGINS,
                                      PAIRED_RISK_WEIGHTS))
        for config in configurations:
            action = np.zeros(len(keys), dtype=int)
            for h in training:
                inner = tuple(f for f in training if f != h)
                action[rows((h,))] = switch(inner, (h,), *config)
            # The native outcome used here is held within the outer training set.
            # Neither the policy fit nor calibration receives outer held labels.
            result = stats(training_rows, action[training_rows], nested_native)
            rank = tuple(min(row[k] for row in result.values()) for k in (
                "delta_pp", "total_saving_pct", "generated_saving_pct"))
            collection.append((rank, config))
        return collection

    all_reports, all_settings = {}, {}
    controls_report = stats(index, np.zeros(len(keys), dtype=int), baseline)
    for target in PLANNING_SAVINGS:
        selected, settings = np.zeros(len(keys), dtype=int), {}
        for fold in groups:
            training = tuple(f for f in groups if f != fold)
            calibrated = [row for row in calibration(training) if row[0][2] >= target]
            if not calibrated:
                settings[fold] = dict(status="no_entry_policy_within_training_budget")
                continue
            _, config = max(calibrated, key=lambda item: item[0])
            mode, price, margin, risk = config
            selected[rows((fold,))] = switch(training, (fold,), *config)
            settings[fold] = dict(mode=mode, price=price, switch_margin=margin, paired_risk_price=risk)
        by_question = {}
        for (qid, _), choice in zip(keys, selected, strict=True):
            assert by_question.setdefault(qid, choice) == choice
        all_settings[target] = settings
        all_reports[target] = stats(index, selected, baseline)
    return all_reports, all_settings, controls_report


def run(root):
    data = load(root)
    results, settings, controls_report = decisions(data)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    for filename in ("PRICE_ONLY.json", "MARGIN_ONLY.json"):
        old = folder / filename
        if old.exists():
            data[-1][str(old.relative_to(root))] = portable_voc.hash_file(old)
    audit = folder / "AUDIT.next"
    audit.write_text(json.dumps(dict(results=results, planning_cases=settings, native_reference=controls_report,
        tested_margins=SWITCH_MARGINS, tested_risk_prices=PAIRED_RISK_WEIGHTS,
        sources=data[-1], runner=portable_voc.hash_file(Path(__file__)),
        downstream_runner=portable_voc.hash_file(Path(evaluate.__code__.co_filename)),
        scope="Exposed 477 development panel. One question-only choice shared by both seeds. "
              "One paid solver per request. The native solver's continuation and restart price "
              "and all predictions used in the entry training labels are refit inside the "
              "relevant training folds. If a planning target cannot be calibrated, that fold "
              "uses the existing native route. Token receipts use original measured groupings."),
        indent=2) + "\n")
    audit.replace(folder / "AUDIT.json")
    for cap, rows in results.items():
        print(cap, {s: (v["correct"], round(v["generated_saving_pct"], 3),
                       round(v["total_saving_pct"], 3), v["actions"], v["passes"]) for s, v in rows.items()}, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
