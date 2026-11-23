"""Evaluate a common pre-generation menu with exact short-solve receipts on both cohorts."""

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
from mmlupro_cap320_mid_continuation_route import incorporate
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
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-prompt-native-joint-development"
OPTIONS = ("native_512", "blind_112", "blind_224", "readout_432", "readout_448")
PRICES = (0., .00005, .0001, .0002, .0004, .0008, .0016, .0032)
MARGINS = (0., .025, .075, .15)
RISK = (0., .10, .25)
PLANNING_SAVINGS = (50, 50.25, 50.5, 50.75, 51, 51.25, 51.5, 51.75, 52, 54)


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


def run(root):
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
    def forecast(train, test, mode):
        train_rows, test_rows = rows(train), rows(test)
        incumbent = held_native(train)
        target = short[train_rows, :, :2] - incumbent[train_rows, None, :2]
        uncertain = (target[:, :, 0] < 0) | (short[sister[train_rows], :, 0] < incumbent[sister[train_rows], None, 0])
        target = np.concatenate((target, uncertain[:, :, None]), axis=2).reshape(len(train_rows), -1)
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
        return result.reshape(len(test_rows), len(OPTIONS) - 1, 3)

    def choose(estimate, price, margin, risk):
        score = estimate[:, :, 0] - price * estimate[:, :, 1] - margin - risk * estimate[:, :, 2].clip(0, 1)
        return np.argmax(np.c_[np.zeros(len(score)), score], axis=1)

    final_native = held_native(held_folds)
    results, settings = {}, {}
    baseline = summary(universe, np.zeros(len(keys), dtype=int), final_native)
    assert np.array_equal(final_native[:t], menu477[np.arange(t), native["trace"]])
    for seed in np.unique(seeds477):
        row = baseline[int(seed)]
        assert all(row[k] == reference_477[str(seed)][k] for k in ("correct", "generated", "submitted"))
    calibrations = {}
    for fold in held_folds:
        learn = tuple(f for f in held_folds if f != fold)
        training = rows(learn)
        nested_native = held_native(learn)[training]
        candidates = []
        for mode, price, margin, risk in product(("numeric", "lexical", "batch_numeric", "batch_lexical"),
                                                 PRICES, MARGINS, RISK):
            picks = np.zeros(len(keys), dtype=int)
            for inner in learn:
                branch = tuple(f for f in learn if f != inner)
                picks[rows((inner,))] = choose(forecast(branch, (inner,), mode), price, margin, risk)
            result = summary(training, picks[training], nested_native)
            rank = tuple(min(row[k] for row in result.values()) for k in (
                "delta_pp", "total_saving_pct", "generated_saving_pct"))
            candidates.append((rank, (mode, price, margin, risk)))
        calibrations[fold] = learn, candidates
    for target in PLANNING_SAVINGS:
        selected = np.full(len(keys), OPTIONS.index("readout_448"), dtype=int)
        configs = {}
        for fold, (learn, compared) in calibrations.items():
            candidates = [item for item in compared if item[0][2] >= target]
            if candidates:
                _, (mode, price, margin, risk) = max(candidates, key=lambda row: row[0])
                selected[rows((fold,))] = choose(forecast(learn, (fold,), mode), price, margin, risk)
                configs[fold] = dict(mode=mode, price=price, margin=margin, risk=risk)
            else:
                configs[fold] = dict(fallback="readout_448")
        assert np.array_equal(selected, selected[sister])
        results[target], settings[target] = summary(universe, selected, final_native), configs
        print(target, {s: (v["correct"], round(v["generated_saving_pct"], 3), v["passes"])
                      for s, v in results[target].items()}, flush=True)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    for filename in ("INTEGER_TARGETS.json", "FRACTIONAL_TARGETS.json"):
        earlier = folder / filename
        if earlier.is_file():
            previous = read(earlier)
            assert json.loads(json.dumps(baseline)) == previous["native_reference"]
            sources[str(earlier.relative_to(root))] = portable_voc.hash_file(earlier)
    temporary = folder / "AUDIT.next"
    temporary.write_text(json.dumps(dict(results=results, settings=settings, native_reference=baseline,
        sources=sources, runner=portable_voc.hash_file(Path(__file__)),
        dependencies={name: portable_voc.hash_file(Path(__file__).with_name(name)) for name in (
            "mmlupro_prompt_native_switch.py", "mmlupro_cap512_residual_routing.py")},
        scope="Exposed joint 477 and 485 development. Measured cold alternatives pay one path only. "
              "Use shared 512 continuation and omit late natural restarts on both panels so every "
              "action has matched receipts. Its calibration uses only 477 training folds. Its "
              "decisions for entry training labels are cross-fitted inside the relevant split, "
              "so held 477 questions cannot influence the labels through the 485 branch. "
              "Before generation, choose a common cap for both seeds from observable question "
              "features and authored categories. Batch-aware variants also use distributions of "
              "public question features in the batch, known before any generation. The original question and physical batch "
              "members stay in one fold. No independent inference or new adaptive timing."),
        indent=2) + "\n")
    temporary.replace(folder / "AUDIT.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
