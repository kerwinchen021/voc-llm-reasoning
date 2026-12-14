"""Audit attainable robustness and marginal value of proposed training actions on exposed ARC."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
import portable_voc


def upper_bound(values, control, names):
    ns, nq, na, nf = values.shape
    assert ns == 2 and nf == 3
    width = nq * na + 1
    lower = np.r_[np.zeros(width-1), -nq]
    upper = np.r_[np.ones(width-1), nq]
    constraints, low, high = [], [], []
    for j in range(nq):
        row = np.zeros(width)
        row[j*na:(j+1)*na] = 1
        constraints.append(row)
        low.append(1)
        high.append(1)
    for k in range(ns):
        constraints.append(np.r_[2 * values[k, :, :, 1].ravel(), 0])
        low.append(-np.inf)
        high.append(control[k, 1])
        constraints.append(np.r_[-values[k, :, :, 0].ravel(), 1])
        low.append(-np.inf)
        high.append(-control[k, 0])

    def optimize(obj):
        sol = milp(obj, integrality=np.ones(width), bounds=Bounds(lower, upper),
                   constraints=LinearConstraint(np.stack(constraints), low, high),
                   options={"mip_rel_gap": 0.})
        assert sol.success and sol.mip_gap == 0
        return np.rint(sol.x).astype(int)

    peak = optimize(np.r_[np.zeros(width-1), -1])[-1]
    lower[-1] = peak
    sol = optimize(np.r_[values[..., 2].sum(axis=0).ravel(), 0])
    pick = sol[:-1].reshape(nq, na)
    assert np.all(pick.sum(axis=1) == 1)
    score = (values * pick[None, :, :, None]).sum(axis=(1, 2))
    assert np.all(2*score[:, 1] <= control[:, 1]) and min(score[:, 0]-control[:, 0]) == peak
    return dict(worst_gain=int(peak), correct_gen_total=score.tolist(),
                counts=dict(zip(names, pick.sum(axis=0).tolist(), strict=True)))


def run(root):
    src = root / "arc-original-action-at-gate/MULTI_ACTION_BOUND.json"
    a = read(src)
    all_names = a["actions"]
    base = ["original70", "short_vote", "visible96"]
    arms = [base] + [base+[name] for name in all_names if name not in base] + [all_names]
    datasets = {}
    seen = set()
    for panel, rows in a["case_values"].items():
        keys = sorted(rows["103303"])
        assert set(keys) == set(rows["103307"]) and not seen.intersection(keys)
        seen.update(keys)
        datasets[panel] = np.array([[rows[s][k] for k in keys] for s in ("103303", "103307")], dtype=int)
    datasets["pooled"] = np.concatenate(list(datasets.values()), axis=1)
    results = {}
    for panel, values in datasets.items():
        control = values[:, :, all_names.index("original70")].sum(axis=1)
        groups = {}
        for names in arms:
            menu = "all" if names == all_names else "phase1" if names == base else "plus_"+names[-1]
            selected = np.take(values, [all_names.index(n) for n in names], axis=2)
            groups[menu] = upper_bound(selected, control, names)
        results[panel] = dict(n=values.shape[1], control_correct_gen_total=control.tolist(), menus=groups)
    atomic(src.with_name("TRAINING_MENU_BOUND.json"), dict(independent=False, by_panel=results,
        source_sha256=portable_voc.hash_file(src), runner_sha256=portable_voc.hash_file(Path(__file__)),
        seeds=[103303,103307], scope="Outcome-aware oracle, one action per question shared by both seeds. Optimize worst per-seed correct-count gain with separate half-generation budgets. Among optima minimize summed input plus generated tokens. Pooling shares each seed's budget across ARC sources. This bounds action availability only, not learnability."))
    for panel, group in results.items():
        print(panel, {name: m["worst_gain"] for name,m in group["menus"].items()})


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
