"""Bound what selective Original70 execution could recover on the exposed panels."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import ROOT


def solve(primary,other,baseline,goal):
    # A single binary decision per question applies to both seeds.
    n=primary.shape[1]
    starting=primary.sum(axis=1)
    delta=other-primary
    mat=np.vstack([delta[:,:,j] for j in (0,1,2)])
    low=np.r_[goal-starting[:,0],np.full(4,-np.inf)]
    high=np.r_[np.full(2,np.inf),baseline[:,1]//2-starting[:,1],baseline[:,2]-starting[:,2]]
    # Lexicographic within the budget: fewest purchased, then smallest generated spend.
    coefficient=1+2*abs(delta[:,:,1]).sum()+delta[:,:,1].sum(axis=0)
    res=milp(coefficient,integrality=np.ones(n),bounds=Bounds(0,1),
             constraints=LinearConstraint(mat,low,high),options={"mip_rel_gap":0.})
    if res.status==2:
        return None
    if not res.success:
        raise RuntimeError(res.message)
    picked=np.rint(res.x).astype(int)
    actual=starting+(delta*picked[None,:,None]).sum(axis=1)
    assert np.all(actual[:,0]>=goal) and np.all(2*actual[:,1]<=baseline[:,1]) and np.all(actual[:,2]<=baseline[:,2])
    return dict(purchases=int(sum(picked)),totals=actual.tolist())


def run(root):
    parent=root/ROOT/"range-training-mixed";live=parent/"live"
    report=read(live/"VERIFIED.json")
    for n,h in report["receipts"].items():
        checked_batch(live/n,h)
    groups={}
    for panel,ss in report["details"].items():
        cells=[sorted(ss[s],key=lambda r:r["id"]) for s in ("103303","103307")]
        assert [r["id"] for r in cells[0]]==[r["id"] for r in cells[1]]
        baseline=np.array([[[r["baseline_hit"],r["baseline_gen"],r["baseline_total"]] for r in rows] for rows in cells])
        primary=np.array([[[r["hit"],r["gen"],r["total"]] for r in rows] for rows in cells])
        chained=baseline.copy()
        chained[:,:,1:]+=primary[:,:,1:]
        sums=baseline.sum(axis=1)
        goals={"strict":sums[:,0]+1,"parity":sums[:,0],"ceiling_clipped":np.minimum(sums[:,0]+1,len(cells[0]))}
        groups[panel]={name:{label:solve(primary,alt,sums,target) for label,target in goals.items()}
                       for name,alt in (("route_before_inference",baseline),("run_both_and_use_original",chained))}
    atomic(parent/"FALLBACK_BOUND.json",dict(independent=False,source=hash_file(live/"VERIFIED.json"),by_panel=groups,
           scope="Label-informed feasibility only. Same questions bought across seeds, full original costs, if post-answer all primary costs charged too. Half generation and no total token increase per seed. The ceiling-clipped diagnostic caps requested correct answers at panel size; never counts as a strict pass. No selected question IDs exported for training."))
    print(groups)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
