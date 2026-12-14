"""Evaluate a common pre-generation menu with exact short-solve receipts on both cohorts."""

import argparse
from functools import lru_cache
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import HashingVectorizer
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_frozen_gate import cost_coefficients
from mmlupro_cap512_joint_routing import decision_features
from mmlupro_cap512_pooled_freeze import fit_pooled_gate
from mmlupro_cap512_retry_risk import logistic_probability
from mmlupro_early_stop_conditional_risk import complete_transfer
from mmlupro_exact_correction import stem
from mmlupro_first_pass_blind import cost
from mmlupro_first_pass_blind_485 import NAME as ACQUIRE
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY
from mmlupro_mixed_training_data import load as load_panels
from mmlupro_near_cap_routing import load_near
from mmlupro_prompt_native_switch import load as load_477
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-prompt-native-joint-development"
CANDIDATE = "mmlupro-prompt-batch-candidate-development"
OPTIONS = ("native_512", "blind_112", "blind_224", "readout_432", "readout_448")
PRICES = (0., .00005, .0001, .0002, .0004, .0008, .0016, .0032)
MARGINS = (0., .025, .075, .15)
RISK = (0., .10, .25)
PLANNING_SAVINGS = (50, 50.25, 50.5, 50.75, 51, 51.25, 51.5, 51.75, 52, 54)
BATCH_ALLOWANCE = (350, 365, 380, 395, 410, 425, 440, 460)


def new_blind(root, questions, batches, keys, sources):
    audit_path = root / ACQUIRE / "AUDIT.json"
    proof = read(audit_path)
    status = read(audit_path.with_name("manifest.json"))
    assert (status["status"], status["states"], status["errors"]) == ("complete", 970, 0)
    assert proof["registration"] == status["registration"] and proof["batches"] == status["batches"]
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path) == proof["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    received, states = {}, {}
    for name, ids, seed, _, base, _ in batches:
        file = proof["batches"][name]
        block = checked_batch(root / file["path"], file["sha256"])
        assert (block["ids"], block["seed"]) == (ids, seed)
        for qid, blind, row in zip(ids, block["rows"], base["rows"], strict=True):
            key = qid, seed
            assert key not in received and key == (row["id"], row["seed"])
            received[key] = [cost(blind, cap, questions[qid], tokenizer)[:3] for cap in (112, 224)]
            states[key] = row
    assert set(received) == set(states) == set(keys)
    sources[str(audit_path.relative_to(root))] = portable_voc.hash_file(audit_path)
    return np.asarray([received[k] for k in keys]), [states[k] for k in keys]


def continuation_choices(gate, design, allowed, slots):
    chosen = np.zeros(len(design), dtype=int)
    best = np.zeros(len(design), dtype=float)
    price = gate["settings"]["price"]
    for label, model in gate["actions"].items():
        arm = slots[label]
        p, gain, lose = (logistic_probability(model[k], design) for k in ("base", "corrects", "regresses"))
        estimator = model["cost"]
        standardized = (design - estimator["center"]) / estimator["scale"]
        projected = estimator["weight"][0] + standardized @ estimator["weight"][1:]
        utility = (1 - p) * gain - p * lose - price * projected
        update = allowed[:, arm] & (utility > best)
        best[update], chosen[update] = utility[update], arm
    return chosen


def allocate(utilities, predicted, layout, allowance):
    """Allocate a shared pre-generation token allowance across a batch."""
    sentinel = len(utilities)
    present = layout != sentinel
    assert np.isfinite(predicted).all() and np.isfinite(utilities).all()
    utility = np.pad(utilities.clip(-2., 2.), ((0, 1), (0, 0)))[layout]
    costs = np.pad(np.ceil(np.maximum(1., predicted)), ((0, 1), (0, 0)))[layout]
    budget = allowance * present.sum(axis=1)
    lo = np.zeros(len(layout))
    hi = np.full(len(layout), 5.)

    def spend(choice):
        return np.take_along_axis(costs, choice[:, :, None], axis=2)[:, :, 0].sum(axis=1)

    cheapest = np.where(costs == costs.min(axis=2, keepdims=True), utility, -np.inf).argmax(axis=2)
    chosen = cheapest.copy()
    unconstrained = utility.argmax(axis=2)
    room = spend(unconstrained) <= budget
    chosen[room] = unconstrained[room]
    for _ in range(19):
        midpoint = (lo + hi) / 2
        proposed = (utility - midpoint[:, None, None] * costs).argmax(axis=2)
        within = spend(proposed) <= budget
        lo = np.where(within, lo, midpoint)
        hi = np.where(within, midpoint, hi)
        chosen[within & ~room] = proposed[within & ~room]
    assert np.all((spend(chosen) <= budget) | (spend(cheapest) > budget))
    result = np.empty(sentinel, dtype=int)
    result[layout[present]] = chosen[present]
    return result


def run(root, budget_mode=False, freeze=False):
    native = {}
    keys477, ref477, folds477, seeds477, menu477, blind477, _, _, _, sources = load_477(root, native)
    loader_categories, source_panels = load_panels(root)
    late_names, mid_panels = incorporate(root, source_panels)
    mid_panels["485"] = complete_transfer(root, mid_panels["485"])
    first, second = mid_panels["477"], mid_panels["485"]
    assert (first.keys, first.folds.tolist(), first.seeds.tolist()) == (keys477, folds477.tolist(), seeds477.tolist())
    assert np.array_equal(ref477, first.original)
    versions = [{study: load_near(root, p, study, cap, len(loader_categories))
                 for study, p in mid_panels.items()} for cap in (432, 448)]
    for panels in versions:
        for panel in panels.values():
            sources.update(panel.sources)
    _, q477, _, _ = controls(root, "477")
    _, q485, _, batches = controls(root, "485")
    blind485, observed485 = new_blind(root, q485, batches, second.keys, sources)
    subjects = {**q477, **q485}
    assert len(subjects) == len(q477) + len(q485) == 962
    keys = (*keys477, *second.keys)
    t = len(keys477)
    universe = np.arange(len(keys))
    folds = np.r_[folds477, second.folds]
    seeds = np.r_[seeds477, second.seeds]
    reference = np.r_[ref477, second.original]
    held_folds = tuple(map(int, np.unique(folds)))
    short = np.column_stack((np.r_[blind477, blind485],
        *[np.r_[p["477"].ledger[:, EARLY, None], p["485"].ledger[:, EARLY, None]] for p in versions]))
    assert short.shape == (len(keys), 4, 3)
    checkpoint_485 = np.asarray([
        np.r_[decision_features(q485[qid], {"answer": row["answer"]}, True)[0],
              [q485[qid]["category"] == label for label in native["categories"]]]
        for (qid, _), row in zip(second.keys, observed485, strict=True)
    ])
    assert checkpoint_485.shape[1] == native["design"].shape[1]
    available_485 = {name: i for i, name in enumerate(late_names[:ACTIONS.index("end_with_384_recovery")])}
    proof_477 = root / "mmlupro-cap512-mid-resume-routing-development" / "AUDIT.json"
    reference_477 = read(proof_477)["results"]["up_to_320"]["result"]["continuation_only"]
    x = np.asarray([np.r_[features(subjects[qid]), [subjects[qid]["category"] == label
        for label in loader_categories]] for qid, _ in keys])
    batch_names = np.r_[first.batches, second.batches]
    prompt_group = np.array([name.rsplit("-", 1)[0] for name in batch_names])
    prompt_context = np.empty((len(keys), 2 * x.shape[1]))
    for group in np.unique(prompt_group):
        in_group = prompt_group == group
        prompts = x[in_group]
        prompt_context[in_group] = np.r_[prompts.mean(axis=0), prompts.std(axis=0)]
    context_design = np.c_[x, prompt_context]
    vectorizer = HashingVectorizer(n_features=8192, ngram_range=(1, 2), stop_words="english",
                                   alternate_sign=False)
    terms = vectorizer.transform([stem(subjects[qid]["question"]) for qid, _ in keys])
    semantic = (terms @ terms.T).toarray()
    seats = {}
    for i, (qid, _) in enumerate(keys):
        seats.setdefault(qid, []).append(i)
    sister = np.empty(len(keys), dtype=int)
    for a, b in seats.values():
        assert folds[a] == folds[b] and seeds[a] != seeds[b]
        assert prompt_group[a] == prompt_group[b]
        sister[a], sister[b] = b, a

    @lru_cache(maxsize=None)
    def rows(groups):
        return universe[np.isin(folds, groups)]

    @lru_cache(maxsize=None)
    def base(learn, hold):
        test = rows(hold)
        inside = test < t
        local, remote = test[inside], test[~inside] - t
        selected = native["policies"]["continue_only"](learn, hold)
        chosen = menu477[local, selected]
        penalty, price = native["policies"]["continuation_settings"](learn)
        train = rows(learn)
        train = train[train < t]
        settings = dict(penalty=penalty, price=price)
        gate = fit_pooled_gate(native["design"], menu477, native["allowed"], train, native["labels"], settings)
        follow = continuation_choices(gate, checkpoint_485[remote], second.eligible[remote], available_485)
        return np.r_[chosen, second.ledger[remote, follow]]

    @lru_cache(maxsize=None)
    def held_native(groups):
        outcome = np.zeros((len(keys), 3), dtype=int)
        for fold in groups:
            fit_groups = tuple(f for f in groups if f != fold)
            outcome[rows((fold,))] = base(fit_groups, (fold,))
        return outcome

    def summary(index, selected, late):
        ledger = np.column_stack((late[:, None], short[index]))
        actual = ledger[np.arange(len(index)), selected]
        result = {}
        for seed in sorted(set(seeds[index])):
            current = seeds[index] == seed
            c, g, entered = map(int, actual[current].sum(axis=0))
            original, out, total = map(int, reference[index[current]].sum(axis=0))
            n = int(current.sum())
            result[int(seed)] = dict(n=n, correct=c, original_correct=original,
                delta_pp=100 * (c - original) / n, generated=g, submitted=entered,
                generated_saving_pct=100 * (1 - g / out), total_saving_pct=100 * (1 - (g + entered) / total),
                passes=1000 * (c - original) >= n and 2 * g <= out,
                actions=dict(zip(OPTIONS, np.bincount(selected[current], minlength=len(OPTIONS)).tolist(), strict=True)))
        return result

    @lru_cache(maxsize=None)
    def training_targets(train):
        train_rows = rows(train)
        incumbent = held_native(train)
        target = short[train_rows, :, :2] - incumbent[train_rows, None, :2]
        uncertain = (target[:, :, 0] < 0) | (short[sister[train_rows], :, 0] < incumbent[sister[train_rows], None, 0])
        target = np.concatenate((target, uncertain[:, :, None]), axis=2).reshape(len(train_rows), -1)
        if budget_mode:
            # Estimate absolute cost directly. The held Original70 costs are
            # used only to audit the result and calibrate training splits.
            absolute = np.c_[incumbent[train_rows, 1], short[train_rows, :, 1]]
            target = np.c_[target, absolute]
        return target

    @lru_cache(maxsize=None)
    def forecast(train, test, mode):
        train_rows, test_rows = rows(train), rows(test)
        target = training_targets(train)
        design = context_design if mode.startswith("batch") else x
        if not mode.endswith("lexical"):
            result = fit_ridge(design[train_rows], design[test_rows], target, 80.)
        else:
            center = design[train_rows].mean(axis=0)
            scale = np.maximum(design[train_rows].std(axis=0), 1e-7)
            f = np.clip((design[train_rows] - center) / scale, -6., 6.)
            g = np.clip((design[test_rows] - center) / scale, -6., 6.)
            gram = semantic[np.ix_(train_rows, train_rows)] + f @ f.T / f.shape[1]
            test_kernel = semantic[np.ix_(test_rows, train_rows)] + g @ f.T / f.shape[1]
            mean = target.mean(axis=0)
            gram[np.diag_indices_from(gram)] += 4.
            result = test_kernel @ solve(gram, target - mean, assume_a="pos") + mean
        if budget_mode:
            return result[:, :-len(OPTIONS)].reshape(len(test_rows), len(OPTIONS) - 1, 3), result[:, -len(OPTIONS):]
        return result.reshape(len(test_rows), len(OPTIONS) - 1, 3)

    @lru_cache(maxsize=None)
    def allocation_layout(held):
        ids = rows(held)
        representatives = np.flatnonzero(ids < sister[ids])
        twins = np.searchsorted(ids, sister[ids[representatives]])
        assert np.array_equal(ids[twins], sister[ids[representatives]])
        _, groups = np.unique(prompt_group[ids[representatives]], return_inverse=True)
        count = np.bincount(groups)
        order = np.argsort(groups, kind="stable")
        starts = np.r_[0, count.cumsum()[:-1]]
        layout = np.full((len(count), count.max()), len(representatives), dtype=int)
        layout[groups[order], np.arange(len(order)) - starts[groups[order]]] = order
        assert np.array_equal(np.sort(layout[layout < len(representatives)]), np.arange(len(representatives)))
        return representatives, twins, layout

    def choose(estimate, price, margin, risk):
        score = estimate[:, :, 0] - price * estimate[:, :, 1] - margin - risk * estimate[:, :, 2].clip(0, 1)
        return np.argmax(np.c_[np.zeros(len(score)), score], axis=1)

    @lru_cache(maxsize=None)
    def choose_for_split(train, test, mode, resource, margin, risk):
        estimate = forecast(train, test, mode)
        if not budget_mode:
            return choose(estimate, resource, margin, risk)
        gains, projected = estimate
        reps, twins, layout = allocation_layout(test)
        score = gains[reps, :, 0] - margin - risk * gains[reps, :, 2].clip(0, 1)
        one = allocate(np.c_[np.zeros(len(reps)), score], projected[reps], layout, resource)
        chosen = np.empty(len(rows(test)), dtype=int)
        chosen[reps], chosen[twins] = one, one
        return chosen

    final_native = held_native(held_folds)
    results, settings = {}, {}
    baseline = summary(universe, np.zeros(len(keys), dtype=int), final_native)
    assert np.array_equal(final_native[:t], menu477[np.arange(t), native["trace"]])
    for seed in np.unique(seeds477):
        row = baseline[int(seed)]
        assert all(row[k] == reference_477[str(seed)][k] for k in ("correct", "generated", "submitted"))
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    fractional = folder / "FRACTIONAL_TARGETS.json"
    if budget_mode:
        assert fractional.is_file()
        sources[str(fractional.relative_to(root))] = portable_voc.hash_file(fractional)
    modes = ("numeric", "lexical", "batch_numeric", "batch_lexical")
    resource_grid = BATCH_ALLOWANCE if budget_mode else PRICES
    guard_grid = ((0., .05, .10), (0., .10)) if budget_mode else (MARGINS, RISK)

    @lru_cache(maxsize=None)
    def calibrate(learn):
        training = rows(learn)
        nested_native = held_native(learn)[training]
        candidates = []
        for mode, resource, margin, risk in product(modes, resource_grid, *guard_grid):
            picks = np.zeros(len(keys), dtype=int)
            for inner in learn:
                branch = tuple(f for f in learn if f != inner)
                picks[rows((inner,))] = choose_for_split(branch, (inner,), mode, resource, margin, risk)
            result = summary(training, picks[training], nested_native)
            rank = tuple(min(row[k] for row in result.values()) for k in (
                "delta_pp", "total_saving_pct", "generated_saving_pct"))
            candidates.append((rank, (mode, resource, margin, risk)))
        return candidates

    calibrations = {fold: tuple(f for f in held_folds if f != fold) for fold in held_folds}
    held_choices = {}
    for target in PLANNING_SAVINGS:
        selected = np.full(len(keys), OPTIONS.index("readout_448"), dtype=int)
        configs = {}
        for fold, learn in calibrations.items():
            compared = calibrate(learn)
            candidates = [item for item in compared if item[0][2] >= target]
            if candidates:
                _, (mode, resource, margin, risk) = max(candidates, key=lambda row: row[0])
                selected[rows((fold,))] = choose_for_split(learn, (fold,), mode, resource, margin, risk)
                resource_key = "allowance_per_question" if budget_mode else "price"
                configs[fold] = dict(mode=mode, margin=margin, risk=risk, **{resource_key: resource})
            else:
                configs[fold] = dict(fallback="readout_448")
        assert np.array_equal(selected, selected[sister])
        results[target], settings[target] = summary(universe, selected, final_native), configs
        if freeze and all(v["passes"] for v in results[target].values()):
            held_choices[target] = selected
        print(target, {s: (v["correct"], round(v["generated_saving_pct"], 3), v["passes"])
                      for s, v in results[target].items()}, flush=True)
    for filename in ("INTEGER_TARGETS.json", "FRACTIONAL_TARGETS.json"):
        earlier = folder / filename
        if earlier.is_file():
            previous = read(earlier)
            assert json.loads(json.dumps(baseline)) == previous["native_reference"]
            sources[str(earlier.relative_to(root))] = portable_voc.hash_file(earlier)
    output = folder / ("BATCH_BUDGET.json" if budget_mode else "AUDIT.json")
    if freeze:
        from mmlupro_prompt_native_live import choose_entry
        from stochastic_voc.mmlupro_numeric_control_online import atomic

        review = read(output)
        assert budget_mode and json.loads(json.dumps(results)) == review["results"]
        assert json.loads(json.dumps(settings)) == review["settings"]
        if not held_choices:
            raise ValueError("No batch-budget configuration meets all four development gates.")
        target = max(held_choices, key=lambda k: tuple(min(v[field] for v in results[k].values()) for field in (
            "delta_pp", "total_saving_pct", "generated_saving_pct")))
        full = [item for item in calibrate(held_folds) if item[0][2] >= target]
        if not full:
            raise ValueError("Full development calibration has no configuration within the planning budget.")
        _, choice = max(full, key=lambda item: item[0])

        def entry(learn, cfg):
            training = rows(learn)
            target_values = training_targets(learn)
            design = context_design if cfg["mode"].startswith("batch") else x
            matrix = design[training]
            if cfg["mode"].endswith("lexical"):
                center, scale = matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-7)
                normalized = ((matrix - center) / scale).clip(-6., 6.)
                gram = semantic[np.ix_(training, training)] + normalized @ normalized.T / normalized.shape[1]
                gram[np.diag_indices_from(gram)] += 4.
                mean = target_values.mean(axis=0)
                fitted = solve(gram, target_values - mean, assume_a="pos")
                words = terms[training].tocsr()
                model = dict(center=center.tolist(), scale=scale.tolist(), training_numeric=normalized.tolist(),
                    text_shape=list(words.shape), text_values=words.data.tolist(), text_columns=words.indices.tolist(),
                    text_offsets=words.indptr.tolist(), dual=fitted.tolist(), response_mean=mean.tolist())
            else:
                model = cost_coefficients(matrix, target_values)
            return dict(configuration=cfg, model=model)

        mode, allowance, margin, risk = choice
        config = dict(mode=mode, allowance_per_question=allowance, margin=margin, risk=risk)
        final_entry = json.loads(json.dumps(entry(held_folds, config)))
        by_fold = {fold: json.loads(json.dumps(entry(learn, settings[target][fold])))
                   for fold, learn in calibrations.items() if "mode" in settings[target][fold]}
        res = {}
        full_native = base(held_folds, held_folds)
        for batch in sorted(set(batch_names)):
            ids = np.flatnonzero(batch_names == batch)
            prompt = [subjects[keys[i][0]] for i in ids]
            fold = int(folds[ids[0]])
            assert np.all(folds[ids] == fold)
            held = (choose_entry(prompt, loader_categories, by_fold[fold]) if fold in by_fold else
                    [settings[target][fold]["fallback"]] * len(ids))
            assert held == [OPTIONS[i] for i in held_choices[target][ids]], batch
            selected = choose_entry(prompt, loader_categories, final_entry)
            cost_ledger = np.column_stack((full_native[ids, None], short[ids]))
            res[batch] = [dict(id=keys[i][0], seed=int(seeds[i]), entry_action=action,
                correct=int(row[0]), generated=int(row[1]), submitted=int(row[2]))
                for i, action, row in zip(ids, selected, cost_ledger[
                    np.arange(len(ids)), [OPTIONS.index(a) for a in selected]], strict=True)]
        for a, b in seats.values():
            left = next(row for row in res[batch_names[a]] if row["id"] == keys[a][0])
            right = next(row for row in res[batch_names[b]] if row["id"] == keys[b][0])
            assert left["entry_action"] == right["entry_action"]
        assert sum(map(len, res.values())) == len(keys) == 1924
        penalty, price = native["policies"]["continuation_settings"](held_folds)
        long_gate = fit_pooled_gate(native["design"], menu477, native["allowed"], np.arange(t),
                                    native["labels"], dict(penalty=penalty, price=price))
        candidate = root / CANDIDATE
        candidate.mkdir(exist_ok=True)
        development_sha = portable_voc.hash_file(REG.with_name("cohort477.jsonl"))
        cross_sha = portable_voc.hash_file(portable_voc.CROSS.with_name("cohort485.jsonl"))
        weights = dict(schema=1, algorithm="prompt_batch_budget_v1", model=portable_voc.MODEL_SHA,
            q=portable_voc.Q_SHA, development_sha256=development_sha, cross_development_sha256=cross_sha,
            categories=native["categories"], entry_categories=loader_categories,
            sklearn_version=version("scikit-learn"), held_assessment_ready=True,
            folds={"0": dict(entry=final_entry, continuation=long_gate,
                restart=dict(original=native["labels"][0], width=native["uncapped_width"],
                             settings=dict(price=None), actions={}))})
        for filename, payload in (("FULL_DEV_WEIGHTS.json", weights), ("DEV_DECISIONS.json", res)):
            atomic(candidate / filename, payload)
        products = {k: portable_voc.hash_file(candidate / k) for k in ("FULL_DEV_WEIGHTS.json", "DEV_DECISIONS.json")}
        atomic(candidate / "AUDIT.json", dict(case=target, held_scoring=results[target], states=len(keys),
            held_assessment_ready=True, prediction_replay_states=len(keys), products=products,
            source=str(output.relative_to(root)), source_sha256=portable_voc.hash_file(output),
            fully_fit_settings=config, runner=portable_voc.hash_file(Path(__file__)),
            scope="Frozen development candidate. The target maximizes the worst seed accuracy gain among "
                  "configurations meeting all four point gates, with total then generated savings as tie "
                  "breakers. The independent datasets have not been used."))
        print("Frozen", target, "with all", len(keys), "held entry decisions reproduced.", flush=True)
        return

    temporary = output.with_suffix(".next")
    temporary.write_text(json.dumps(dict(results=results, settings=settings, native_reference=baseline,
        sources=sources, runner=portable_voc.hash_file(Path(__file__)),
        batch_budget=budget_mode, tested_allowances=BATCH_ALLOWANCE if budget_mode else None,
        dependencies={name: portable_voc.hash_file(Path(__file__).with_name(name)) for name in (
            "mmlupro_prompt_native_switch.py", "mmlupro_cap512_residual_routing.py")},
        scope="Exposed joint 477 and 485 development. Measured cold alternatives pay one path only. "
              "Use shared 512 continuation and omit late natural restarts on both panels so every "
              "action has matched receipts. Its calibration uses only 477 training folds. Its "
              "decisions for entry training labels are cross-fitted inside the relevant split, "
              "so held 477 questions cannot influence the labels through the 485 branch. "
              "Before generation, choose a common cap for both seeds from observable question "
              "features and authored categories. Batch-aware variants also use distributions of "
              "public question features in the batch, known before any generation. The budget "
              "variant allocates estimated absolute generation costs within each batch. "
              "The original question and physical batch "
              "members stay in one fold. No independent inference or new adaptive timing."),
        indent=2) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch-budget", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    run(args.root, args.batch_budget or args.freeze, args.freeze)
