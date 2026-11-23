"""Learn when a cheap standalone calculation needs a native draft on exposed data."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_joint_routing import decision_features
from mmlupro_first_pass_blind import NAME as ACQUIRE, archived_rows, cost, historical, score_existing
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_near_cap_headroom import bounded_accuracy
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import options
from mmlupro_two_stage_correction import text_evidence
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-first-pass-blind-routing-development"
PHYSICAL = ACQUIRE.removesuffix("-development") + "-physical-development"
PRICES = (None, 0., .000025, .00005, .0001, .0002, .0004, .0008, .0016, .0032)
PENALTY = 80.


@dataclass(frozen=True)
class Panel:
    keys: tuple
    before: np.ndarray
    both: np.ndarray
    different: np.ndarray
    original: np.ndarray
    blind: np.ndarray
    native: np.ndarray
    groups: np.ndarray
    seeds: np.ndarray


def evidence(receipt, cap, problem, tokenizer):
    profile = receipt["profiles"][str(cap)]
    hit, generated, submitted, value = cost(receipt, cap, problem, tokenizer)
    readout = profile.get("readout")
    prefix = tokenizer.decode(receipt["draw"]["token_ids"][:cap], skip_special_tokens=True)
    signals = [*text_evidence(prefix, value), profile["generated"], readout is None,
               bool(readout), readout["margin"] if readout else 0.]
    return (hit, generated, submitted), value, signals


def build(root, study, cap, archive, proof, physical=None):
    _, questions, _, batches = controls(root, study)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    assert portable_voc.hash_file(portable_voc.MODEL.with_name("tokenizer.json")) == proof["registration"]["tokenizer"]
    first = read(root / "mmlupro-477-full-batch-development" / "AUDIT.json")
    roster, folds_by_question = {}, {}
    for name, ids, seed, short, native, original in batches:
        relative = f"{study}/{name}"
        if physical is not None:
            if relative not in physical["receipts"]:
                continue
            saved = checked_batch(root / PHYSICAL / relative, physical["receipts"][relative])
            assert (saved["ids"], saved["seed"], saved["anchor"]) == (ids, seed, proof["batches"][relative])
            replies = saved["rows"]
        else:
            replies = archived_rows(root, archive, first, name, ids, seed, short)
        controls_at_cap = checked_batch(root / NEAR / relative, proof["batches"][relative])
        assert (controls_at_cap["ids"], controls_at_cap["seed"]) == (ids, seed)
        earlier = prefix_rows(native["rows"], 448, tokenizer)
        recorded = reconcile(native, tokenizer)
        fold = sha256(("draft-action-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
        for i, (qid, receipt, initial, option) in enumerate(zip(ids, replies, original["rows"],
                controls_at_cap["arms"]["448"]["rows"], strict=True)):
            q = questions[qid]
            assert (qid, seed) == (initial["problem_id"], initial["seed"])
            blind, value, signal = evidence(receipt, cap, q, tokenizer)
            late = score_existing(earlier, i, q, tokenizer, option, recorded[i])
            old = initial["correct"], initial["output_tokens"], initial["input_tokens_submitted"]
            question_features = features(q)
            early_features = np.r_[question_features, signal]
            chosen = option["value"] if option else proposal(native["rows"][i]["accepted"], options(q["question"]))
            left = numeric_value(value)
            right = numeric_value(chosen) if chosen else None
            differ = right != left
            assert differ or blind[0] == late[0]
            distance = float(abs(right - left) / max(1, abs(left), abs(right))) if right is not None else 0.
            native_features, _ = decision_features(q, earlier[i], True)
            features_both = np.r_[early_features, native_features[len(question_features):],
                                 bool(option), option["margin"] if option else 0.,
                                 right is not None, distance]
            assert (qid, seed) not in roster
            assert folds_by_question.setdefault(qid, fold) == fold
            roster[qid, seed] = (early_features, features_both, differ, old, blind, late, fold, seed)
    result = Panel(tuple(roster), *map(np.asarray, zip(*roster.values(), strict=True)))
    assert np.isfinite(result.before).all() and np.isfinite(result.both).all()
    expected = 954 if physical is None else 96
    assert len(result.keys) == expected
    return result


def summarize(panel, rows, asked, use_native):
    assert np.all(~use_native | asked)
    blind, native = panel.blind[rows], panel.native[rows]
    hits = np.where(use_native, native[:, 0], blind[:, 0])
    paid = blind[:, 1:] + np.where(asked[:, None], native[:, 1:], 0)
    result = {}
    for seed in sorted(set(panel.seeds[rows])):
        keep = panel.seeds[rows] == seed
        right = int(hits[keep].sum())
        generated, submitted = map(int, paid[keep].sum(axis=0))
        old, ceiling, submitted_ref = map(int, panel.original[rows[keep]].sum(axis=0))
        n = int(keep.sum())
        result[int(seed)] = dict(n=n, correct=right, original_correct=old, delta_pp=100 * (right - old) / n,
            generated=generated, submitted=submitted, generated_saving_pct=100 * (1 - generated / ceiling),
            total_saving_pct=100 * (1 - (generated + submitted) / (ceiling + submitted_ref)),
            passes=1000 * (right - old) >= n and 2 * generated <= ceiling,
            requested_native=int(asked[keep].sum()), used_native=int(use_native[keep].sum()))
    return result


def hindsight(panel):
    alternative = np.c_[np.maximum(panel.blind[:, 0], panel.native[:, 0]), panel.blind[:, 1:] + panel.native[:, 1:]]
    choices = np.stack((panel.blind, alternative), axis=1)
    eligible = np.ones(choices.shape[:2], dtype=bool)
    out = {}
    for seed in sorted(set(panel.seeds)):
        rows = panel.seeds == seed
        budget = int(panel.original[rows, 1].sum()) // 2
        if choices[rows, 0, 1].sum() <= budget:
            upper = bounded_accuracy(choices[rows], eligible[rows], budget)
        else:
            upper = None
        out[int(seed)] = upper
    return out


def evaluate(train, physical, smart):
    groups = tuple(map(int, sorted(set(train.groups))))
    arrays = (train, *physical)

    @lru_cache(maxsize=None)
    def subset(which, kept):
        return np.flatnonzero(np.isin(arrays[which].groups, kept))

    @lru_cache(maxsize=None)
    def accept(train_groups, target, test_groups):
        test = arrays[target]
        test_rows = subset(target, test_groups)
        if not smart:
            return np.ones(len(test_rows), dtype=bool)
        source = subset(0, train_groups)
        disagreements = source[train.different[source]]
        estimate = fit_ridge(train.both[disagreements], test.both[test_rows],
                             (train.native[disagreements, 0] - train.blind[disagreements, 0]), PENALTY)
        return (estimate > 0) & test.different[test_rows]

    @lru_cache(maxsize=None)
    def first(train_groups, target, test_groups):
        chosen_for_training = np.zeros(len(train.keys), dtype=bool)
        for fold in train_groups:
            remaining = tuple(f for f in train_groups if f != fold)
            chosen_for_training[subset(0, (fold,))] = accept(remaining, 0, (fold,))
        source, destination = subset(0, train_groups), subset(target, test_groups)
        improvement = (train.native[source, 0] - train.blind[source, 0]) * chosen_for_training[source]
        response = np.c_[improvement, train.native[source, 1]]
        return fit_ridge(train.before[source], arrays[target].before[destination], response, PENALTY)

    def prediction(train_groups, target, test_groups, price):
        if price is None:
            no = np.zeros(len(subset(target, test_groups)), dtype=bool)
            return no, no
        estimate = first(train_groups, target, test_groups)
        asked = estimate[:, 0] > price * np.maximum(1., estimate[:, 1])
        return asked, asked & accept(train_groups, target, test_groups)

    def calibrate(outer_train):
        ranked = []
        selection = subset(0, outer_train)
        for price in PRICES:
            asked = np.zeros(len(train.keys), dtype=bool)
            use = asked.copy()
            for fold in outer_train:
                rest = tuple(f for f in outer_train if f != fold)
                own = subset(0, (fold,))
                asked[own], use[own] = prediction(rest, 0, (fold,), price)
            held = summarize(train, selection, asked[selection], use[selection])
            if min(r["generated_saving_pct"] for r in held.values()) >= 50:
                order = tuple(min(row[k] for row in held.values()) for k in
                              ("delta_pp", "total_saving_pct", "generated_saving_pct"))
                ranked.append((order, price))
        return max(ranked, key=lambda item: item[0])[1]

    outcomes = []
    settings = {fold: calibrate(tuple(f for f in groups if f != fold)) for fold in groups}
    all_fit_price = calibrate(groups)
    for dest, panel in enumerate(arrays):
        asked = np.zeros(len(panel.keys), dtype=bool)
        use = asked.copy()
        if dest == 2:  # The 485 pilot shares no questions with the 477 training records.
            asked, use = prediction(groups, dest, groups, all_fit_price)
        else:
            for fold in groups:
                selected = subset(dest, (fold,))
                if len(selected):
                    rest = tuple(f for f in groups if f != fold)
                    asked[selected], use[selected] = prediction(rest, dest, (fold,), settings[fold])
        outcomes.append(summarize(panel, np.arange(len(panel.keys)), asked, use))
    return dict(nested=outcomes[0], physical_477=outcomes[1], transfer_physical_485=outcomes[2],
                calibrations=settings, transfer_price=all_fit_price)


def run(root):
    archive, sources = historical(root)
    near_path = root / NEAR / "AUDIT.json"
    live_path = root / PHYSICAL / "AUDIT.json"
    prior_path = root / ACQUIRE / "AUDIT.json"
    near, physical, prior = map(read, (near_path, live_path, prior_path))
    progress = read(live_path.with_name("manifest.json"))
    assert (progress["status"], progress["states"], progress["errors"]) == ("complete", 192, 0)
    assert physical["registration"] == progress["registration"] and len(physical["receipts"]) == 24
    sources.update({str(p.relative_to(root)): portable_voc.hash_file(p) for p in (near_path, live_path, prior_path)})
    results = {}
    for cap in (112, 224):
        training = build(root, "477", cap, archive, near)
        pilots = tuple(build(root, study, cap, archive, near, physical) for study in ("477", "485"))
        assert set(pilots[0].keys) <= set(training.keys)
        assert not (set(k[0] for k in pilots[1].keys) & set(k[0] for k in training.keys))
        zero = np.zeros(len(training.keys), dtype=bool)
        check = summarize(training, np.arange(len(training.keys)), zero, zero)
        for seed, row in check.items():
            assert all(row[key] == prior["by_seed"][str(seed)][f"blind_{cap}"][key]
                       for key in ("n", "correct", "generated", "submitted"))
        results[cap] = dict(standalone=check, oracle=hindsight(training),
                            accept_native=evaluate(training, pilots, False),
                            learned_adoption=evaluate(training, pilots, True))
        for mode in ("accept_native", "learned_adoption"):
            case = results[cap][mode]
            print(cap, mode, "oracle", results[cap]["oracle"], flush=True)
            for panel in ("nested", "physical_477", "transfer_physical_485"):
                print(panel, {seed: (v["correct"], round(v["generated_saving_pct"], 3),
                      round(v["total_saving_pct"], 3), v["requested_native"], v["passes"])
                      for seed, v in case[panel].items()}, flush=True)
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    staged = folder / "AUDIT.next"
    staged.write_text(json.dumps(dict(results=results, sources=sources, runner=portable_voc.hash_file(Path(__file__)),
        scope="Exposed development. Start with the blind pass and decide whether to pay for the independent "
              "448 draft. When launched, both prompts and generations are charged even when the blind answer "
              "is retained. Prices and later adoption labels are nested within question and batch folds. "
              "Physical redraw of 477 shares the original question folds. The 485 pilot is outside 477 training. "
              "The hindsight upper bound uses each answer's observed correctness. No adaptive wall time."),
        indent=2) + "\n")
    staged.replace(folder / "AUDIT.json")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
