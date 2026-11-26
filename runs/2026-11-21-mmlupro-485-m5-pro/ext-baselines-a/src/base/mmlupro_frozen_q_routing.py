"""Evaluate frozen-Q routing from the actual first 64 tokens of each development trace."""

from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features as question_features
from mmlupro_route_confirmation import REG, SEEDS
import portable_voc


PRICES = (None, 0., .000025, .00005, .0001, .00015, .00025, .00035, .0005, .00075, .001)
PENALTIES = (20., 80., 240.)


def q_features(adapter, state):
    from voc_controller.state import ACTIONS, eligible, features

    allowed = eligible(state, 512, 4096)
    if not allowed:
        return np.zeros(20)
    _, means, individual, _ = adapter.predict(state, allowed)
    protocol = adapter.artifact["collection_manifest"].get("verification_protocol", 1)
    differences = adapter.model.advantages(features(state, protocol), allowed)
    return np.array([
        number
        for action in ACTIONS
        for number in (
            float(action in means),
            means.get(action, 0.) - means["STOP"] if action in means else 0.,
            individual.get(action, {}).get("std", 0.),
            differences.get(action, {}).get("std", 0.),
            differences.get(action, {}).get("lower", 0.),
        )
    ])


def run(root):
    from stochastic_voc.adapter import FrozenQAdapter
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read
    from voc_controller.state import State

    reg_hash = portable_voc.hash_file(REG)
    registration = portable_voc.verify_inputs(REG, reg_hash)
    q = FrozenQAdapter(portable_voc.source_path(registration["original"]["path"]),
                       expected_sha256=portable_voc.Q_SHA)
    if registration["original"]["sha256"] != q.sha256:
        raise ValueError("Registration does not use the frozen Original70 checkpoint")
    prior = root / "mmlupro-477-route-confirmation"
    short = root / "mmlupro-477-full-batch-development"
    base_audit, short_audit = (read(p / "AUDIT.json") for p in (prior, short))
    problems = {r["id"]: r for r in map(json.loads, REG.with_name("cohort477.jsonl").read_text().splitlines())}

    rows, designs = [], {kind: [] for kind in ("state", "state_and_q", "q")}
    route_seconds = 0.
    for name, digest in sorted(short_audit["batch_hashes"].items()):
        a, b = prior / "batches" / name, short / "batches" / name
        assert portable_voc.hash_file(a) == base_audit["verified_batches"][name]
        assert portable_voc.hash_file(b) == digest
        old, cheap = read(a), read(b)
        assert (old["ids"], old["seed"]) == (cheap["ids"], cheap["seed"])
        fold = sha256(("frozen-q-router-v1|" + name.split("-", 1)[0]).encode()).digest()[0] % 5
        for pid, original, fast in zip(old["ids"], old["arms"]["original70"]["rows"], cheap["rows"], strict=True):
            seed = old["seed"]
            assert (original["problem_id"], original["seed"]) == (fast["problem_id"], fast["seed"]) == (pid, seed)
            state = State.from_dict(fast["state"])
            assert state.problem_id == pid and state.prefix_seed == seed and len(state.reasoning) <= 64
            from voc_controller.state import features as state_features
            start = perf_counter()
            control_features = np.r_[question_features(problems[pid]), state_features(state)]
            estimates = q_features(q, state)
            route_seconds += perf_counter() - start
            designs["state"].append(control_features)
            designs["q"].append(estimates)
            designs["state_and_q"].append(np.r_[control_features, estimates])
            # The long branch executes its own native prefix. Charge the already observed 64-token
            # state independently. The short branch already includes that checkpoint.
            rows.append((pid, seed, fold, int(original["correct"]), int(fast["correct"]),
                         original["output_tokens"], fast["output_tokens"], len(state.reasoning)))

    assert len({(r[0], r[1]) for r in rows}) == 2 * len(problems) == 954
    assert all(len({r[2] for r in rows if r[0] == pid}) == 1 for pid in problems)
    designs = {kind: np.array(data) for kind, data in designs.items()}
    seed, fold, bh, sh, bg, sg, prefix = np.array([r[1:] for r in rows]).T
    cost = np.c_[bg + prefix, sg]
    gain = bh - sh
    target = np.c_[gain, cost[:, 0] - cost[:, 1], cost]
    items = np.arange(len(rows))

    def route(prediction, price):
        if price is None:
            return np.zeros(len(prediction), dtype=bool)
        return prediction[:, 0] > price * np.maximum(64., prediction[:, 1])

    def assess(chosen, ids, forecast=None):
        output = {}
        for s in SEEDS:
            mask = seed[ids] == s
            subset = ids[mask]
            take = chosen[mask]
            spent = np.where(take, cost[subset, 0], cost[subset, 1])
            result = dict(
                questions=int(mask.sum()), switched=int(take.sum()),
                correct=int(np.where(take, bh[subset], sh[subset]).sum()),
                baseline_correct=int(bh[subset].sum()),
                delta_pp=float(100 * (gain[subset] * (take - 1)).mean()),
                generated_saving_pct=float(100 * (1 - spent.sum() / bg[subset].sum())),
            )
            if forecast is not None:
                f = forecast[mask]
                predicted = np.maximum(1., np.where(take, f[:, 2], f[:, 3]))
                result["generated_cost_wape_pct"] = float(100 * np.abs(predicted - spent).sum() / spent.sum())
            output[s] = result
        return output

    report = {}
    for name, x in designs.items():
        selected = {}
        decision = np.zeros(len(rows), dtype=bool)
        forecasts = np.empty((len(rows), target.shape[1]))
        for f in range(5):
            training, test = items[fold != f], items[fold == f]
            candidates = []
            for penalty in PENALTIES:
                inner = np.empty((len(training), target.shape[1]))
                training_fold = fold[training]
                for g in sorted(set(training_fold)):
                    held = training_fold == g
                    group = training[~held]
                    inner[held] = fit_ridge(x[group], x[training[held]], target[group], penalty)
                for price in PRICES:
                    stats = assess(route(inner, price), training)
                    saving = min(s["generated_saving_pct"] for s in stats.values())
                    if saving >= 50:
                        candidates.append((min(s["delta_pp"] for s in stats.values()), saving, penalty, price))
            _, _, penalty, price = max(candidates, key=lambda v: v[:2])
            predicted = fit_ridge(x[training], x[test], target[training], penalty)
            decision[test] = route(predicted, price)
            forecasts[test] = predicted
            selected[f] = dict(penalty=penalty, price=price)
        report[name] = dict(by_seed=assess(decision, items, forecasts), selected_by_fold=selected)
    out = root / "mmlupro-frozen-q-routing-development"
    out.mkdir(exist_ok=True)
    receipt = dict(
        finished=utc(), scope="Nested batch-grouped replay on the exposed MMLU-Pro 477 development questions. "
        "Observe at most 64 actual generated tokens before routing. The long branch pays for a fresh "
        "Original70 run in addition to the initial checkpoint. Both seeds stay in the same outer "
        "fold. Batch shapes after routing, exact submitted inputs and end-to-end timing require live testing.",
        q_sha256=q.sha256, base_model_sha256=portable_voc.MODEL_SHA, cohort_registration_sha256=reg_hash,
        baseline_audit_sha256=portable_voc.hash_file(prior / "AUDIT.json"),
        short_audit_sha256=portable_voc.hash_file(short / "AUDIT.json"),
        runner_sha256=portable_voc.hash_file(Path(__file__)), cpu_features_seconds=route_seconds,
        always_short=assess(np.zeros(len(rows), dtype=bool), items), comparisons=report,
    )
    atomic(out / "AUDIT.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
