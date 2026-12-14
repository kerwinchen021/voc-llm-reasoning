"""Minimum changes from the frozen Q with a larger menu of already measured complete actions."""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from buy_native_answer import ROOT,SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def feasible(costs,anchor,control,target):
    n,k=costs.shape[:2];mat=costs.reshape(n*k,2,3).transpose(1,2,0)
    score=np.ones((n,k))
    score[np.arange(n),anchor]=0
    matrix=np.concatenate([np.repeat(np.eye(n),k,axis=1),mat[:,0],mat[:,1],mat[:,2]])
    lo=np.r_[np.ones(n),target,[-np.inf]*4]
    hi=np.r_[np.ones(n),[np.inf]*2,control[:,1]//2,control[:,2]]
    res=milp(score.ravel(),integrality=np.ones(n*k),bounds=Bounds(0,1),constraints=LinearConstraint(matrix,lo,hi),options={"mip_rel_gap":0.})
    if res.status==2:return None
    if not res.success:raise RuntimeError(res.message)
    chosen=np.rint(res.x).reshape(n,k).astype(int)
    assert np.all(chosen.sum(axis=1)==1)
    at=np.einsum("ij,ijsc->sc",chosen,costs)
    assert np.all(at[:,0]>=target) and np.all(2*at[:,1]<=control[:,1]) and np.all(at[:,2]<=control[:,2])
    return dict(changes=int((score*chosen).sum()),example_totals=at.tolist())


def run(root):
    base=root/ROOT;parent=base/"range-training-mixed/original-pairs/stratified/capped-tail"
    q=parent/"budget-split/source-q";dest=q/"alternatives"
    paired=read(dest/"AUDIT.json")
    first=read(q/"live/VERIFIED.json")["by_panel"]
    fix=base/"sciq/word-numbers/resume16-live/AUDIT.json";fixed=read(fix)["paired"]
    reports={}
    for panel,rows in paired["rows"].items():
        old=parent/("prospective-math/live" if panel=="MathQA" else "science-live")
        margin=read(old/"VERIFIED.json")["rows"][panel]
        decisions={r["id"]:int(r["long"]) for r in first[panel][str(SEEDS[0])]["rows"]}
        ids=sorted(rows);menu=["64.160","128.96","margin","original"]
        if panel in fixed:menu.append("fixed16")
        costs=np.empty((len(ids),len(menu),2,3),int)
        for j,seed in enumerate(map(str,SEEDS)):
            prev={r["id"]:r for r in margin[seed]}
            assert decisions=={r["id"]:int(r["long"]) for r in first[panel][seed]["rows"]}
            for i,k in enumerate(ids):
                short,long,orig=rows[k][seed];assert orig==prev[k]["control"]
                actions=[short,long,prev[k]["candidate"],orig]
                if panel in fixed:
                    alt=fixed[panel][seed][k]
                    assert alt[::2]==orig
                    actions.append(alt[1::2])
                costs[i,:,j]=actions
        control=costs[:,3].sum(axis=0);anchor=[decisions[k] for k in ids]
        reports[panel]=dict(actions=menu,strict=feasible(costs,anchor,control,control[:,0]+1),
            match=feasible(costs,anchor,control,control[:,0]),original=control.tolist())
    atomic(dest/"EXTENDED_MENU.json",dict(source=hash_file(dest/"AUDIT.json"),fixed=hash_file(fix),by_panel=reports,
        scope="Hindsight only: optimistic choice at entry among complete measured policies, one decision per question shared across seeds. Minimize number of changed Q decisions under half generation and nonincreasing total cost per seed. Costs exclude a switching surcharge because the decision is at entry. Matched rates are separate from strict improvement; no wall prediction or independent qualification."))
    print({p:v["strict"] for p,v in reports.items()})

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
