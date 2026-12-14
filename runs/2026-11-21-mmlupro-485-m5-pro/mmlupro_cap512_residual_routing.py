"""Keep the capped continuation policy fixed and price independent restarts separately."""

from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mmlupro_cap512_continuation import LABELS, NAME as CONTINUATION
from mmlupro_cap512_joint_routing import INDEPENDENT, load_panel
from mmlupro_draft_action_audit import PENALTIES, PRICES
from mmlupro_route_confirmation import SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-residual-routing-development"
ACTIONS = (*LABELS, *INDEPENDENT)
RESTART = tuple(range(len(LABELS), len(ACTIONS)))


def allocate_restarts(scores, legal, seeds, arms, allowance):
    """Spend the same predicted-token allowance per eligible state in each seed."""
    selected = np.zeros(len(seeds), dtype=int)
    gains, costs = scores[:, 1:, 0], np.maximum(1., scores[:, 1:, 1])
    for seed in SEEDS:
        rows = legal[:, 1:] & (seeds == seed)[:, None]
        capacity = allowance * int(rows.any(axis=1).sum())
        eligible = np.argwhere(rows & (gains > 0))
        if not len(eligible):
            continue
        i, j = eligible.T
        priority = np.argsort(-(gains[i,j]/costs[i,j]),kind="stable")
        for row, arm in eligible[priority]:
            cost = costs[row, arm]
            if not selected[row] and cost <= capacity:
                selected[row] = arms[arm + 1]
                capacity -= cost
    return selected


def evaluate(design, raw, ledger, allowed, original, folds, seeds, audited, restart_panel=None,
             restart_predictor=None, restart_penalties=PENALTIES, actions=ACTIONS, continuation_labels=LABELS,
             continuation_predictor=None, continuation_penalties=PENALTIES, restart_allowances=None,
             replay_trace=None, joint_continuation_predictor=None, full_calibration=None,
             planning_generation_pct=50, continuation_selector=None, split_policy=None):
    assert 0 < planning_generation_pct <= 50
    restart = (design, ledger, allowed) if restart_panel is None else restart_panel
    start = len(continuation_labels)
    continuation_arms, restart_arms = tuple(range(1,start)), tuple(range(start,len(actions)))
    assert actions[:start] == continuation_labels and restart[1].shape[1] == len(actions)
    chooser_modes = {"continue":(raw, ledger, allowed, continuation_arms), "restart":(*restart, restart_arms)}
    predictors = {"continue":continuation_predictor,"restart":restart_predictor}
    targets = {stage:records[:, :, :2] - records[:, :1, :2]
               for stage, (_, records, _, _) in chooser_modes.items()}
    keys = tuple(map(int, np.unique(folds)))
    indices = np.arange(len(folds))

    @lru_cache(maxsize=None)
    def subset(group):
        return indices[np.isin(folds, group)]

    @lru_cache(maxsize=None)
    def predict(train, hold, penalty, stage):
        x, _, exists, arms = chooser_modes[stage]
        training, test = subset(train), subset(hold)
        if stage == "continue" and joint_continuation_predictor is not None:
            return joint_continuation_predictor(x,training,test,exists,arms,penalty)
        values = np.zeros((len(test), 1 + len(arms), 2))
        for j, action in enumerate(arms, start=1):
            seen = training[exists[training, action]]
            if len(seen):
                target = targets[stage][seen, action]
                predictor = predictors[stage]
                values[:, j] = (predictor(x, seen, test, target, penalty)
                               if predictor else fit_ridge(x[seen], x[test], target, penalty))
        return values

    def choose(scores, ids, price, stage):
        if price is None:
            return np.zeros(len(ids), dtype=int)
        _, _, exists, scope_arms = chooser_modes[stage]
        arms = np.asarray((0, *scope_arms))
        legal = exists[ids[:, None], arms]
        if stage == "restart" and restart_allowances is not None:
            return allocate_restarts(scores,legal,seeds[ids],arms,price)
        utility = np.where(legal,scores[:,:,0]-price*scores[:,:,1],-np.inf)
        if stage == "continue" and continuation_selector is not None:
            return arms[continuation_selector(utility,ids)]
        return arms[np.argmax(utility,axis=1)]

    def combine(before, after):
        assert not np.any((before > 0) & (after > 0))
        return before + after

    def metrics(rows, chosen, records):
        result = {}
        values = records[rows, chosen]
        for seed in SEEDS:
            selected = seeds[rows] == seed
            n = int(selected.sum())
            old_hit, old_generated, old_total = original[rows[selected]].sum(axis=0)
            hit, generated, submitted = values[selected].sum(axis=0)
            counts = np.bincount(chosen[selected], minlength=len(actions)).tolist()
            result[seed] = dict(n=n, correct=int(hit), original_correct=int(old_hit),
                delta_pp=float(100*(hit-old_hit)/n), generated=int(generated), submitted=int(submitted),
                generated_saving_pct=float(100*(1-generated/old_generated)),
                total_saving_pct=float(100*(1-(generated+submitted)/old_total)),
                remaining_generated_tokens=int(old_generated//2 - generated),
                actions=dict(zip(actions, counts, strict=True)))
        return result

    def calibrate(train, stage, first):
        rows = subset(train)
        limits = {seed:int(original[rows[seeds[rows]==seed],1].sum())*planning_generation_pct//100
                  for seed in SEEDS}
        feasible = []
        penalties = continuation_penalties if stage == "continue" else restart_penalties
        settings = restart_allowances if stage == "restart" and restart_allowances is not None else PRICES
        for penalty in penalties:
            forecasts = {}
            for inner in train:
                fit = tuple(f for f in train if f != inner)
                forecasts[inner] = predict(fit, (inner,), penalty, stage)
            for price in settings:
                result = np.zeros(len(folds), dtype=int)
                for inner in train:
                    ids = subset((inner,))
                    result[ids] = choose(forecasts[inner], ids, price, stage)
                observed = metrics(rows, combine(first[rows], result[rows]), chooser_modes[stage][1])
                saving = min(v["generated_saving_pct"] for v in observed.values())
                if all(v["generated"]<=limits[seed] for seed,v in observed.items()):
                    feasible.append((min(v["delta_pp"] for v in observed.values()), saving, penalty, price))
        return max(feasible, key=lambda value:value[:2])[2:] if feasible else (penalties[0], None)

    zero = np.zeros(len(folds), dtype=int)

    @lru_cache(maxsize=None)
    def cap_config(groups):
        return calibrate(groups, "continue", zero)

    def cap_choice(train, hold):
        penalty, price = cap_config(train)
        return choose(predict(train, hold, penalty, "continue"), subset(hold), price, "continue")

    def cross_fit_continuation(groups):
        first = zero.copy()
        for inner in groups:
            fit = tuple(f for f in groups if f != inner)
            first[subset((inner,))] = cap_choice(fit, (inner,))
        return first

    @lru_cache(maxsize=None)
    def restart_config(train):
        return calibrate(train, "restart", cross_fit_continuation(train))

    def select_split(train, hold):
        assert train and hold and not set(train) & set(hold)
        base = cap_choice(train, hold)
        penalty, price = restart_config(train)
        added = choose(predict(train, hold, penalty, "restart"), subset(hold), price, "restart")
        return combine(base, added)

    if split_policy is not None:
        split_policy.update(choose=select_split, continue_only=cap_choice,
                            continuation_settings=cap_config)

    controls, decisions = zero.copy(), zero.copy()
    settings = {}
    if audited is not None:
        audited_cfg = {int(f): config for f,config in audited["chosen_by_fold"].items()}
        audited_results = {int(seed): result for seed,result in audited["by_seed"].items()}
    for fold in keys:
        train = tuple(f for f in keys if f != fold)
        test = subset((fold,))
        cap_penalty, cap_price = cap_config(train)
        if audited is not None:
            prior = audited_cfg[fold]
            expected = (prior["penalty"], prior["price"]) if prior else (continuation_penalties[0],None)
            assert (cap_penalty, cap_price) == expected
        controls[test] = cap_choice(train, (fold,))

        # Cross-fit the preceding policy within the outer training data so
        # remaining budgets are never estimated from the outer outcomes.
        penalty, price = restart_config(train)
        estimate = predict(train, (fold,), penalty, "restart")
        added = choose(estimate, test, price, "restart")
        decisions[test] = combine(controls[test], added)
        resource = "price" if restart_allowances is None else "generated_allowance_per_eligible"
        settings[fold] = dict(continuation=dict(penalty=cap_penalty, price=cap_price),
                              restart={"penalty":penalty,resource:price})

    control = metrics(indices, controls, ledger)
    final = metrics(indices, decisions, restart[1])
    for seed in SEEDS:
        if audited is not None:
            ref = audited_results[seed]
            for field in ("correct", "delta_pp", "generated_saving_pct", "total_saving_pct"):
                assert control[seed][field] == ref[field], (seed, field)
            assert all(control[seed]["actions"][a] == ref["actions"][a] for a in continuation_labels)
        assert all(control[seed]["actions"][a] == final[seed]["actions"][a] for a in continuation_labels[1:])
    if replay_trace is not None:
        replay_trace.update(continuation=controls, combined=decisions)
    if full_calibration is not None:
        cap_penalty, cap_price = cap_config(keys)
        penalty, price = calibrate(keys, "restart", controls)
        resource = "price" if restart_allowances is None else "generated_allowance_per_eligible"
        full_calibration.update(continuation=dict(penalty=cap_penalty,price=cap_price),
                                restart={"penalty":penalty,resource:price})
    return dict(continuation_only=control, residual_correction=final, folds=settings)


def run(root):
    start = perf_counter()
    sources, batches, arrays, _ = load_panel(root)
    path = root / CONTINUATION / "AUDIT.json"
    control = read(path)["result"]["nested"]["raw_capped_draft"]
    report = evaluate(*arrays, control)
    runner = Path(__file__)
    destination = root / NAME
    destination.mkdir(exist_ok=True)
    tmp = destination / "AUDIT.next"
    tmp.write_text(json.dumps(dict(batches=batches, states=len(arrays[-1]), sources=sources,
        continuation_audit_sha256=portable_voc.hash_file(path), runner_sha256=portable_voc.hash_file(runner),
        panel_runner_sha256=portable_voc.hash_file(runner.with_name("mmlupro_cap512_joint_routing.py")),
        seconds=perf_counter()-start, results=report, scope="Label-free decisions on outer held batches. Both seeds of a "
        "question stay in the same fold. Continuation choices reproduce the previous audited rule exactly. "
        "Independent restarts use separate hyperparameters and are charged in addition. The second calibration's "
        "training budget uses inner-held continuation decisions, with their own inner calibration. "
        "No adaptive end-to-end timing or work on the independent holdout."), indent=2)+"\n")
    tmp.replace(destination / "AUDIT.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
