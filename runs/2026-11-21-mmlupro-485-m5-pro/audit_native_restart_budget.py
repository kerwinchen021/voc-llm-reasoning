"""Development ceiling for a shared question-level restart choice at measured token costs."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from buy_native_answer import ROOT, SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def ceiling(seeds, paid):
    rows = [{r["id"]: r for r in seeds[str(s)]} for s in SEEDS]
    ids = sorted(rows[0])
    assert set(ids) == set(rows[1])
    original, candidate = [np.array([[r[k][arm] for k in ids] for r in rows]) for arm in ("control", "candidate")]
    # A pre-run switch pays only Original70. A restart after the candidate pays both complete paths.
    delta = original.copy()
    if paid:
        delta[:, :, 0] -= candidate[:, :, 0]
    else:
        delta -= candidate
    base = candidate.sum(axis=1)
    control = original.sum(axis=1)
    n = len(ids)
    # One shared binary decision per question, plus integer t = worst-seed net gain in correct count.
    constraints = []
    upper = []
    for i in range(2):
        constraints.extend([np.r_[-delta[i,:,0], 1], np.r_[delta[i,:,1], 0], np.r_[delta[i,:,2], 0]])
        upper.extend([base[i,0]-control[i,0], control[i,1]//2-base[i,1], control[i,2]-base[i,2]])
    # One point of t dominates every possible change in the count of restart decisions.
    solution = milp(np.r_[np.ones(n), -(n+1)], integrality=np.ones(n+1),
        bounds=Bounds(np.r_[np.zeros(n), -n], np.r_[np.ones(n), n]),
        constraints=LinearConstraint(constraints, -np.inf, upper), options={"mip_rel_gap":0.})
    if solution.status == 2:
        return {"feasible":False}
    if not solution.success:
        raise RuntimeError(solution.message)
    decisions = np.rint(solution.x[:-1]).astype(int)
    outcome = base + np.einsum("sij,i->sj",delta,decisions)
    assert np.all(outcome[:,1]*2 <= control[:,1]) and np.all(outcome[:,2] <= control[:,2])
    gain = int(min(outcome[:,0]-control[:,0]))
    assert gain == round(solution.x[-1])
    return dict(feasible=True, worst_seed_gain=gain, chosen=[k for k,v in zip(ids,decisions,strict=True) if v],
                outcome=outcome.tolist(), original=control.tolist())


def margin_limit(seeds, margins):
    # Enumerate every distinct shared cutoff, including never restarting.
    # Aggregate ties before evaluating a threshold.
    states = []
    original = np.zeros((2,3),dtype=int)
    current = np.zeros_like(original)
    for j,seed in enumerate(SEEDS):
        for row in seeds[str(seed)]:
            base=np.array(row["candidate"])
            long=np.array(row["control"])
            original[j]+=long
            current[j]+=base
            cost=long.copy()
            cost[0]-=base[0]
            states.append((margins[(row["id"],seed)],j,cost))
    groups={}
    for margin,j,cost in states:
        groups.setdefault(margin,np.zeros_like(current))[j]+=cost
    feasible=[]
    for gap in [None,*sorted(groups)]:
        if gap is not None:
            current+=groups[gap]
        if np.all(current[:,1]*2<=original[:,1]) and np.all(current[:,2]<=original[:,2]):
            gain=current[:,0]-original[:,0]
            feasible.append((int(min(gain)),int(sum(gain)),-int(sum(current[:,1])),gap,current.tolist()))
    if not feasible:
        return dict(feasible=False)
    best=max(feasible,key=lambda record:record[:3])
    return dict(feasible=True,worst_seed_gain=best[0],observed_margin_at_most=best[3],
                outcome=best[4],original=original.tolist(),within_budget_cutoffs=len(feasible))


def run(root, role):
    source = root / ROOT / "range-training-mixed/original-pairs/stratified/capped-tail"
    folder = {"math":source/"prospective-math/live","science":source/"science-live"}[role]
    audit = folder / "VERIFIED.json"
    result = {panel:{mode:ceiling(seeds, paid) for mode,paid in [("pre_run",False),("paid_restart",True)]}
              for panel,seeds in read(audit)["rows"].items()}
    margins={}
    contents=read(audit)
    for filename,expected in contents["receipts"].items():
        path=folder/filename
        assert hash_file(path)==expected
        for row in read(path)["arms"]["purchase"]["rows"]:
            key=(row["id"],row["seed"])
            assert key not in margins
            margins[key]=row["first"]["margin"]
    for panel,seeds in contents["rows"].items():
        result[panel]["paid_low_margin_cutoff"]=margin_limit(seeds,margins)
    atomic(folder / "RESTART_CEILING.json", dict(source=hash_file(audit), role=role, by_panel=result,
        scope="Development, label-informed upper bound within the two measured arms and a shared binary decision per question across seeds. Every seed must save at least half of generated tokens and spend no more total tokens than Original70. Pre-run switching is optimistic; post-candidate restart charges both full paths. The low-margin family restarts after paying the candidate and uses only the current seed; a single cutoff is chosen in hindsight over all observed margins per panel. Wall time is not additive across rerouted batches."))
    print({p:{mode:r.get("worst_seed_gain") for mode,r in z.items()} for p,z in result.items()})


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
