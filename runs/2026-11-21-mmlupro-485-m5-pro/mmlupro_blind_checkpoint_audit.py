"""Replay a decision at token 112 using only the visible blind-draft prefix."""

from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mmlupro_blind_restart_audit import load_panel
from mmlupro_bounded_correction import ARMS
from mmlupro_draft_action_audit import stage_replay
from mmlupro_route_confirmation import SEEDS
from mmlupro_two_stage_correction import text_evidence
import portable_voc


LABELS = ("skip", "keep_after_112", "direct_112", "guarded_readout_112",
          "direct_224", "guarded_readout_224")
PRICES = (None, 0., .00015, .00035, .0006, .001, .0015, .003, .006)
PENALTIES = (40., 160.)


def ledger(tokenizer, outcome, rows):
    """Account for one paid prefill and a continuous blind decode."""
    base = np.asarray(outcome["capped_resume"])
    trials = np.array([base, base.copy(), *[outcome[label] for label in LABELS[2:]]]).transpose(1, 0, 2)
    features = np.zeros((len(rows), 14))
    adaptive = np.zeros(trials.shape[:2], dtype=bool)
    tally = Counter()
    for i, row in enumerate(rows):
        if row is None:
            continue
        first = row["profiles"]["112"]
        last = row["profiles"]["224"]
        ids = row["draw"]["token_ids"]
        assert first["generated"] == min(112, len(ids)) and last["generated"] == len(ids)
        assert row["prompt_tokens"] == first["submitted"] == last["submitted"]
        assert tokenizer.decode(ids) == row["draw"]["text"]
        prefix = tokenizer.decode(ids[:112])
        direct = first["direct_choice"]
        # A complete box or EOS observed by the checkpoint prevents any further decode.
        unfinished = len(ids) > 112
        if unfinished:
            assert direct is None
        features[i] = [*text_evidence(prefix, direct), first["generated"], bool(direct),
                       unfinished, prefix.count("\\boxed")]
        adaptive[i, 1:] = (True, bool(direct), not direct, unfinished, unfinished)
        trials[i, 1, 1:] += (first["generated"], first["submitted"])
        tally.update(attemptable=1, unfinished_at_112=int(unfinished), direct_at_112=int(bool(direct)))
    assert tally["attemptable"] == 681
    costs = trials[:, :, 1:] - trials[:, 1:2, 1:]
    assert (costs[adaptive] >= 0).all()
    return trials, features, adaptive, tally


def compare(pre, post, trials, adaptive, reference, folds, seeds):
    indices = np.arange(len(folds))
    fold_ids = tuple(map(int, np.unique(folds)))
    rights = adaptive[:, 1]
    target = trials[:, :, :2] - trials[:, :1, :2]
    marginal = trials[:, :, :2] - trials[:, 1:2, :2]

    @lru_cache(maxsize=None)
    def ids(group):
        return indices[np.isin(folds, group)]

    def picks(prediction, price, allowed):
        score = prediction[:, :, 0] - price * np.maximum(0., prediction[:, :, 1])
        return np.argmax(np.where(allowed, score, -np.inf), axis=1)

    def summary(test, chosen):
        measured = trials[test, chosen]
        reply = {}
        for seed in SEEDS:
            use = seeds[test] == seed
            measured_h, measured_g, measured_i = measured[use].sum(axis=0)
            old, generated, total = reference[test[use]].sum(axis=0)
            delta = measured[use, 0] - trials[test[use], 0, 0]
            reply[seed] = dict(n=int(use.sum()), correct=int(measured_h), original_correct=int(old),
                accuracy_delta_pp=float(100 * (measured_h - old) / use.sum()),
                generated_saving_pct=float(100 * (1 - measured_g / generated)),
                total_saving_pct=float(100 * (1 - (measured_i + measured_g) / total)),
                generated=int(measured_g), submitted=int(measured_i), gains=int((delta > 0).sum()),
                losses=int((delta < 0).sum()), actions=dict(zip(LABELS,
                    np.bincount(chosen[use], minlength=len(LABELS)).tolist(), strict=True)))
        return reply

    @lru_cache(maxsize=None)
    def static_predictions(learn, held, penalty):
        training, test = ids(learn), ids(held)
        active = training[rights[training]]
        forecast = fit_ridge(pre[active], pre[test], target[active, 2:].reshape(len(active), -1), penalty)
        forecast = forecast.reshape(len(test), len(LABELS) - 2, 2)
        return np.concatenate((np.zeros((len(test), 2, 2)), forecast), axis=1)

    @lru_cache(maxsize=None)
    def post_predictions(learn, held, penalty):
        training, test = ids(learn), ids(held)
        forecast = np.zeros((len(test), len(LABELS) - 1, 2))
        for action in range(2, len(LABELS)):
            use = training[adaptive[training, action]]
            assert len(use) > 0
            forecast[:, action - 1] = fit_ridge(post[use], post[test], marginal[use, action], penalty)
        return forecast

    def checkpoint_pick(learn, held, penalty, price):
        allowed = adaptive[ids(held), 1:].copy()
        allowed[:, 0] = True
        return 1 + picks(post_predictions(learn, held, penalty), price, allowed)

    def policy(learn, held, penalty, price, method):
        test = ids(held)
        if price is None:
            return np.zeros(len(test), dtype=int)
        if method == "fixed_before_attempt":
            allowed = np.column_stack((np.ones(len(test), dtype=bool), np.zeros(len(test), dtype=bool),
                                       np.broadcast_to(rights[test, None], (len(test), len(LABELS) - 2))))
            return picks(static_predictions(learn, held, penalty), price, allowed)
        training = ids(learn)
        # Entry must learn on checkpoint decisions cross-fitted inside its own training folds.
        nested = np.zeros(len(folds), dtype=int)
        for group in learn:
            remainder = tuple(x for x in learn if x != group)
            nested[ids((group,))] = checkpoint_pick(remainder, (group,), penalty, price)
        active = training[rights[training]]
        expected = fit_ridge(pre[active], pre[test], target[active, nested[active]], penalty)
        attempt = rights[test] & (expected[:, 0] - price * np.maximum(0., expected[:, 1]) > 0)
        return np.where(attempt, checkpoint_pick(learn, held, penalty, price), 0)

    replay = {"incumbent": summary(indices, np.zeros(len(folds), dtype=int))}
    for mode in ("fixed_before_attempt", "decision_at_112"):
        actions = np.zeros(len(folds), dtype=int)
        config = {}
        for outer in fold_ids:
            learn = tuple(f for f in fold_ids if f != outer)
            feasible = []
            for penalty in PENALTIES:
                for price in PRICES:
                    inner = np.zeros(len(folds), dtype=int)
                    for sub in learn:
                        inner[ids((sub,))] = policy(tuple(f for f in learn if f != sub), (sub,), penalty, price, mode)
                    train = ids(learn)
                    metrics = summary(train, inner[train])
                    saving = min(v["generated_saving_pct"] for v in metrics.values())
                    if saving >= 50.:
                        feasible.append((min(v["accuracy_delta_pp"] for v in metrics.values()), saving, penalty, price))
            baseline_metrics = summary(ids(learn), np.zeros(len(ids(learn)), dtype=int))
            incumbent_saving = min(v["generated_saving_pct"] for v in baseline_metrics.values())
            if feasible:
                _, _, penalty, price = max(feasible, key=lambda row: row[:2])
            else:
                # This menu can only add tokens. It cannot undo an over-budget incumbent.
                assert incumbent_saving < 50.
                penalty, price = PENALTIES[0], None
            actions[ids((outer,))] = policy(learn, (outer,), penalty, price, mode)
            config[outer] = dict(penalty=penalty, price=price, feasible_inner=len(feasible),
                                 worst_seed_incumbent_savings_pct=incumbent_saving)
        replay[mode] = dict(by_seed=summary(indices, actions), folds=config)
    return replay


def shift_budget(pre, cap_design, outcome, possible, baseline, folds, seeds):
    capped = np.asarray(possible["skip_resume_at_cap"])
    # The cap decision receives only pre-recovery features. The correction
    # decisions here are only available after an uncapped answer has been paid for.
    matrix = np.c_[np.where(capped[:, None], 0., pre),
                   np.where(capped[:, None], cap_design, 0.)]
    arms = (*ARMS, *LABELS[2:])
    replay = {}
    for name, menu in (("mandatory_resume", arms), ("shared_budget", ("skip_resume_at_cap", *arms))):
        labels = ("capped_resume", *menu)
        ledger = np.asarray([outcome[label] for label in labels]).transpose(2, 1, 0)
        enabled = np.column_stack([possible[label] for label in labels])
        replay[name] = stage_replay(labels, {"available_draft":matrix}, *ledger, enabled, baseline, folds, seeds)
    return replay


def run(root):
    clock = perf_counter()
    rows, cap_design = [], []
    _, paths, acquisition, outcome, possible, _, _, _, folds, seeds, pre, baseline = load_panel(root, rows, cap_design)
    tokenizer_path = portable_voc.ROOT / portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    trials, extra, adaptive, tally = ledger(tokenizer, outcome, rows)
    pre, baseline, folds, seeds = map(np.asarray, (pre, baseline, folds, seeds))
    report = compare(pre, np.c_[pre, extra], trials, adaptive, baseline, folds, seeds)
    budget = shift_budget(pre, np.asarray(cap_design), outcome, possible, baseline, folds, seeds)
    receipt = dict(states=len(rows), batches=len(acquisition["batches"]), measurement_counts=tally,
        analysis_seconds=perf_counter() - clock,
        source_digests={str(path.relative_to(root)):portable_voc.hash_file(path) for path in paths},
        code_digests={p.name:portable_voc.hash_file(p) for p in
                      (Path(__file__), Path(__file__).with_name("mmlupro_blind_restart_audit.py"), tokenizer_path)},
        results=report, capped_resume_budget_transfer=budget,
        scope="Development-only replay using the exact first 112 tokens of existing greedy 224-token drafts. "
              "The entry decision never sees this prefix. The checkpoint can keep the paid original answer, "
              "return the exact completed numeric choice, pay for guarded option readout, or continue to 224. "
              "Readout margin becomes available only after its paid request. Continuing assumes one persistent KV "
              "cache and one prefill; if resumed via a new model submission, actual input and latency will differ. "
              "A separate fixed-menu test permits selecting the original recovery instead of the measured "
              "continuation for a capped answer, using only the observed truncated draft. Both options retain their "
              "signed token difference, including any recovery charges. "
              "No adaptive wall-clock measurement and no use of the independent holdout.")
    folder = root / "mmlupro-blind-checkpoint-development"
    folder.mkdir(exist_ok=True)
    tmp = folder / "AUDIT.next"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(folder / "AUDIT.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
