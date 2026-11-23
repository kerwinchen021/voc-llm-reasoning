"""Cross-fit a third decision point between the two measured near-cap checkpoints."""

from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_draft_action_audit import PRICES
from mmlupro_early_stop_conditional_risk import complete_transfer, early_risks
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY, PENALTY, PRICE_LATE, RAW
from mmlupro_mixed_training_data import load
from mmlupro_near_cap_headroom import bounded_accuracy
from mmlupro_near_cap_routing import load_near
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-near-cap-cascade-development"
LONG = tuple(i for i, name in enumerate(ACTIONS) if name.startswith("long_"))
CONTINUATION = tuple(i for i, name in enumerate(ACTIONS) if name.endswith(("_112", "_224")) or i in LONG)


def design(panels, action_names, checkpoints):
    def join(dataset, field):
        return np.concatenate([getattr(p, field) for p in dataset.values()])

    final = panels[checkpoints[-1]]
    final_slots = (0, *CONTINUATION, RAW)
    ledger = join(final, "ledger")[:, final_slots]
    eligible = join(final, "eligible")[:, final_slots]
    names = [action_names[i] for i in final_slots]
    features, stops = [], []
    for cap in checkpoints:
        snapshot = panels[cap]
        assert all(p.keys == final[study].keys for study, p in snapshot.items())
        assert np.array_equal(join(snapshot, "ledger")[:, final_slots], ledger[:, :len(final_slots)])
        assert np.array_equal(join(snapshot, "eligible")[:, final_slots], eligible[:, :len(final_slots)])
        costs = join(snapshot, "ledger")[:, EARLY]
        issuable = join(snapshot, "eligible")[:, EARLY]
        assert np.array_equal(costs[~issuable], ledger[~issuable, 0])
        assert np.all(~eligible[:, 1:len(final_slots)].any(axis=1) | issuable)
        if stops:
            assert np.all(~issuable | eligible[:, stops[-1]])
        stops.append(len(names))
        names.append(f"readout_{cap}")
        ledger = np.column_stack((ledger, costs[:, None]))
        eligible = np.column_stack((eligible, issuable))
        features.append(join(snapshot, "early"))
    return (tuple(names), ledger, eligible, join(final, "original"), join(final, "folds"),
            join(final, "seeds"), tuple(features), tuple(stops), join(final, "late"))


def evaluate(panel, calibration):
    names, ledger, legal, original, folds, seeds, features, stops, final_design = panel
    indices = np.arange(len(ledger))
    groups = tuple(map(int, np.unique(folds)))
    seed_values = tuple(map(int, np.unique(seeds)))
    depth = len(stops)
    raw = names.index(ACTIONS[RAW])
    default = np.where(legal[:, raw], raw, 0)
    trial_slots = tuple(range(1, raw))
    trial_labels = ("stop_512", *(names[i] for i in trial_slots))
    trial_allowed = np.column_stack((np.ones(len(indices), dtype=bool), legal[:, trial_slots]))
    trial_costs = np.column_stack((ledger[indices, default][:, None], ledger[:, trial_slots]))
    estimate_final = continuation_risks(trial_costs, trial_labels)

    @lru_cache(maxsize=None)
    def subset(use):
        return indices[np.isin(folds, use)]

    @lru_cache(maxsize=None)
    def final_predictions(train, test):
        return estimate_final(final_design, subset(train), subset(test), trial_allowed, trial_slots, PENALTY)

    @lru_cache(maxsize=None)
    def crossfit(stage, groups_in, prices):
        result = default.copy()
        for fold in groups_in:
            fit_on = tuple(f for f in groups_in if f != fold)
            result[subset((fold,))] = choose(stage, fit_on, (fold,), prices)
        return result

    @lru_cache(maxsize=None)
    def early_predictions(stage, train, test, continuation_price):
        alternatives = crossfit(stage + 1, train, continuation_price)
        option = stops[stage]
        training = subset(train)
        training = training[legal[training, option]]
        rows = subset(test)
        if not len(training):
            return np.zeros((len(rows), 2))
        deltas = ledger[training, option, :2] - ledger[training, alternatives[training], :2]
        incumbent_hit = ledger[indices, alternatives, 0]
        return early_risks(incumbent_hit)(features[stage], training, rows, deltas, PENALTY)

    @lru_cache(maxsize=None)
    def choose(stage, train, test, prices):
        assert len(prices) == depth - stage + 1
        price = prices[0]
        rows = subset(test)
        if stage == depth:
            if price is None:
                return default[rows]
            estimates = final_predictions(train, test)
            utility = estimates[:, :, 0] - price * estimates[:, :, 1]
            best = np.argmax(np.where(trial_allowed[rows], utility, -np.inf), axis=1)
            found = best > 0
            output = default[rows]
            output[found] = best[found]
            return output
        output = choose(stage + 1, train, test, prices[1:])
        if price is None:
            return output
        estimated = early_predictions(stage, train, test, prices[1:])
        stop = legal[rows, stops[stage]] & (estimated[:, 0] - price * estimated[:, 1] > 0)
        return np.where(stop, stops[stage], output)

    def summarize(rows, chosen, with_counts):
        output = {}
        spent = ledger[rows, chosen]
        for seed in seed_values:
            part = seeds[rows] == seed
            right, generated, submitted = map(int, spent[part].sum(axis=0))
            control, control_g, control_t = map(int, original[rows[part]].sum(axis=0))
            n = int(part.sum())
            assert n > 0 and control_g > 0
            output[seed] = dict(n=n, correct=right, original_correct=control, delta_pp=100 * (right - control) / n,
                generated=generated, submitted=submitted, generated_saving_pct=100 * (1 - generated / control_g),
                total_saving_pct=100 * (1 - (generated + submitted) / control_t),
                passes=1000 * (right - control) >= n and 2 * generated <= control_g)
            if with_counts:
                output[seed]["counts"] = dict(zip(names, np.bincount(chosen[part], minlength=len(names)).tolist(),
                                                   strict=True))
        return output

    configs, selected = {}, np.where(legal[:, stops[0]], stops[0], default)
    assert len(groups) > depth + 1
    if calibration == "shared":
        settings = [(price,) * depth + (late,) for late, price in product(PRICE_LATE, PRICES)]
    else:
        assert calibration == "separate"
        settings = [(*prices, late) for late in PRICE_LATE for prices in product(PRICES, repeat=depth)]
    for fold in groups:
        train = tuple(f for f in groups if f != fold)
        training = subset(train)
        best = None
        for prices in settings:
            predicted = crossfit(0, train, prices)[training]
            stats = summarize(training, predicted, False)
            if any(row["generated_saving_pct"] < 50 for row in stats.values()):
                continue
            rank = tuple(min(v[field] for v in stats.values()) for field in
                         ("delta_pp", "total_saving_pct", "generated_saving_pct"))
            if best is None or rank > best[0]:
                best = rank, prices
        if best is None:
            configs[fold] = dict(fallback=names[stops[0]])
            continue
        prices = best[1]
        configs[fold] = dict(early_prices=prices[:-1], late_price=prices[-1])
        selected[subset((fold,))] = choose(0, train, (fold,), prices)
    assert legal[indices, selected].all()
    return dict(by_seed=summarize(indices, selected, True), folds=configs)


def hindsight(panels, action_names):
    results = {}
    for scope, checkpoints in (("432", (432,)), ("448", (448,)), ("432_448", (432, 448)),
                               ("all_four", (320, 384, 432, 448))):
        _, ledger, allowed, original, _, seeds, _, _, _ = design(panels, action_names, checkpoints)
        result = {}
        for seed in sorted(set(seeds)):
            rows = seeds == seed
            budget = int(original[rows, 1].sum()) // 2
            minimum = np.where(allowed[rows], ledger[rows, :, 1], np.inf).min(axis=1).sum()
            bound = bounded_accuracy(ledger[rows], allowed[rows], budget) if minimum <= budget else None
            result[int(seed)] = dict(correct_upper_bound=bound, generation_budget=budget,
                                     minimum_generated=int(minimum))
        results[scope] = result
    return results


def run(root):
    categories, raw = load(root)
    names, original = incorporate(root, raw)
    original["485"] = complete_transfer(root, original["485"])
    panels = {384: contextualize(original)[1]}
    _, raw320 = incorporate(root, rebase_checkpoint(root, raw, len(categories)))
    raw320["485"] = complete_transfer(root, raw320["485"])
    panels[320] = contextualize(raw320)[1]
    for cap in (432, 448):
        snapshots = {study: load_near(root, source, study, cap, len(categories)) for study, source in original.items()}
        panels[cap] = contextualize(snapshots)[1]
    sources = {path: sha for versions in panels.values() for panel in versions.values() for path, sha in panel.sources.items()}
    oracle = hindsight(panels, names)
    for tag, result in oracle.items():
        print("bound", tag, {s: row["correct_upper_bound"] for s, row in result.items()}, flush=True)
    prior = root / "mmlupro-near-cap-routing-development" / "AUDIT.json"
    control = read(prior)["results"]
    sources[str(prior.relative_to(root))] = portable_voc.hash_file(prior)
    report = {}
    for scope in ("477", "joint"):
        views = {cap: {s: v for s, v in cohort.items() if scope == "joint" or s == scope}
                 for cap, cohort in panels.items()}
        report[scope] = {}
        for cap in (432, 448):
            result = evaluate(design(views, names, (cap,)), "shared")
            old = control[str(cap)]["conditional"][scope]["by_seed"]
            for seed, row in result["by_seed"].items():
                reference = old[str(seed)]
                assert all(value == reference[key] for key, value in row.items() if key != "counts"), (
                    scope, cap, seed, row, reference)
                assert {k: v for k, v in row["counts"].items() if v} == {
                    k: v for k, v in reference["counts"].items() if v}
            report[scope][str(cap)] = result
        trial = design(views, names, (432, 448))
        for mode in ("shared", "separate"):
            result = evaluate(trial, mode)
            report[scope][f"cascade_{mode}"] = result
            print(scope, mode, {s: (v["correct"], round(v["generated_saving_pct"], 3),
                round(v["total_saving_pct"], 3), v["passes"]) for s, v in result["by_seed"].items()}, flush=True)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    staged = folder / "AUDIT.next"
    staged.write_text(json.dumps(dict(results=report, hindsight=oracle, sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Development only. Each checkpoint sees its current draft and batch truncation fraction. "
              "A stop pays only its measured readout. The route to the next checkpoint keeps the "
              "native decode running. Future decisions used as training targets are cross-fitted "
              "with the held group absent at every depth. Price selection is nested by shared "
              "question and physical batch folds. The hindsight section knows actual cost and "
              "correctness and is only a bound. No independent evaluation or live adaptive timing."),
        indent=2) + "\n")
    staged.replace(folder / "AUDIT.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
