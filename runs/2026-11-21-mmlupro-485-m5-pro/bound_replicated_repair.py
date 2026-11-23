"""Bound paired action availability using repeated repairs and fixed original controls."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from replay_repair_consensus import collect

SEEDS = (103303, 103307)
ACTIONS = ("accept_first", "repair_once", "restart_after_first")


def dataset(states, panel):
    rows = {(s["id"], s["seed"]): s for s in states if s["panel"] == panel}
    ids = sorted({i for i, _ in rows})
    values = np.zeros((4, 2, len(ids), 3, 3))
    controls = np.zeros((2, len(ids), 3))
    for j, q in enumerate(ids):
        for k, seed in enumerate(SEEDS):
            row = rows[q, seed]
            hit, gen, sub = row["first"]
            ch, cg, cs = row["original"]
            controls[k,j] = ch, cg, cg + cs
            values[:,k,j,0] = hit, gen, gen + sub
            values[:,k,j,2] = ch, gen + cg, gen + cg + sub + cs
            for s, (rh, rg, rs) in enumerate(row["repair"]):
                values[s,k,j,1] = rh, gen + rg, gen + sub + rg + rs
    return ids, values, controls.sum(axis=1)


def totals(values, actions):
    return np.take_along_axis(values, actions[:,:,None,None], axis=2)[:,:,0].sum(axis=1)


def solve(values, control, shared):
    ns, nq, na, _ = values.shape
    # All means use one, three or four continuations. Integer units avoid fractional tie tolerances.
    scale = 12
    scaled = np.rint(values*scale).astype(int)
    assert np.allclose(scaled,values*scale)
    copies = 1 if shared else ns
    size = copies*nq*na
    matrix, lower, upper = [], [], []

    def constraint(coef, lo, hi):
        matrix.append(coef)
        lower.append(lo)
        upper.append(hi)

    slots = np.arange(size).reshape(copies, nq, na)
    for group in slots:
        for ix in group:
            coef = np.zeros(size+1)
            coef[ix] = 1
            constraint(coef, 1, 1)
    cost = np.zeros(size+1)
    for seed, vals in enumerate(scaled):
        indices = slots[0 if shared else seed].ravel()
        coef = np.zeros(size+1)
        coef[indices] = vals[:,:,1].ravel()
        constraint(coef, 0, scale*control[seed,1]/2)
        coef = np.zeros(size+1)
        coef[indices] = -vals[:,:,0].ravel()
        coef[-1] = 1
        constraint(coef, -np.inf, -scale*control[seed,0])
        cost[indices] += vals[:,:,2].ravel()

    def optimize(objective):
        result = milp(objective, integrality=np.ones(size+1),
                      bounds=Bounds(np.r_[np.zeros(size),-nq*scale], np.r_[np.ones(size),nq*scale]),
                      constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap":0.0})
        assert result.success and result.mip_gap < 1e-9
        return result.x

    objective = np.zeros(size+1)
    objective[-1] = -1
    best = optimize(objective)[-1]
    constraint(-objective, round(best), np.inf)
    solution = optimize(cost)[:-1].reshape(copies,nq,na)
    assert np.allclose(solution.sum(axis=2), 1) and np.allclose(solution,np.rint(solution))
    picks = np.broadcast_to(solution.argmax(axis=2),(ns,nq)).copy()
    # A missing repair is identical to accepting the initial answer.
    picks[(picks==1) & (values[:,:,0,1]==values[:,:,1,1])] = 0
    scores = totals(values,picks)
    assert np.all(scores[:,1] <= control[:,1]/2 + 1e-6)
    assert abs(min(scores[:,0]-control[:,0])-best/scale) < 1e-6
    return picks


def summarize(values, picks, controls, n):
    scores = totals(values,picks)
    return dict(correct_generated_total=scores.tolist(), gain_correct=(scores[:,0]-controls[:,0]).tolist(),
                passes_both=bool(np.all(scores[:,0]-controls[:,0] >= .001*n-1e-8)
                                 and np.all(scores[:,1] <= controls[:,1]/2 + 1e-8)))


def run(root):
    folder, receipts = collect(root)
    audit = read(folder/"AUDIT.json")
    results = {}
    for panel in sorted({r["panel"] for r in receipts}):
        ids, draws, controls = dataset(audit["states"], panel)
        results[panel] = group = dict(questions=len(ids), ids=ids, controls=controls.tolist())
        for shared, label in ((True,"same_question_action"),(False,"state_specific_action")):
            scenarios = {}
            for name, values in (("original_repair",draws[0]),("four_draw_mean",draws.mean(axis=0))):
                picks = solve(values, controls, shared)
                scenarios[name] = dict(**summarize(values,picks,controls,len(ids)),choices=picks.tolist())
            held = []
            for k in range(4):
                train = np.delete(draws,k,axis=0).mean(axis=0)
                picks = solve(train, controls, shared)
                held.append(dict(draw=k,choices=picks.tolist(), **summarize(draws[k],picks,controls,len(ids))))
            scenarios["held_repair"] = held
            scenarios["held_average"] = np.mean([v["correct_generated_total"] for v in held],axis=0).tolist()
            group[label] = scenarios
            print(panel,label,scenarios["four_draw_mean"]["gain_correct"],scenarios["held_average"],flush=True)
    atomic(folder/"REPLICATED_MENU_BOUND.json", dict(source=hash_file(folder/"AUDIT.json"),
           runner=hash_file(Path(__file__)),seeds=list(SEEDS),actions=list(ACTIONS),by_panel=results,
           independent=False,scope="Development oracle for fixed first drafts and Original70 outcomes. Within each panel separately, maximize the smaller of the two correct-count gains under half of each control generation total, then minimize summed total tokens. Four-draw means represent one paid repair. Held-repair estimates select using three repair outcomes and evaluate on the other on these same questions; controls and first draws are still visible to the oracle. Shared plans request the same action on both seeds; unavailable repairs automatically accept the first draft. Choices are in ID order. No policy runtime or fresh question test."))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
