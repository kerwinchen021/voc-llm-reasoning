"""Bound joint achievement under the measured stream menu and inspect paired gains."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from fit_stream_review import records
from measure_stream_review import ROOT,STUDY,SEEDS
from mmlupro_blind_option_vectors import atomic
from portable_voc import hash_file


def integer_bound(m,base,shared):
    # Largest common improvement in number correct under one half generation and nonincreasing total.
    ns,n,na,_=m.shape
    shape=(1 if shared else ns,n,na);variables=int(np.prod(shape));A=[];lb=[];ub=[]
    def constraint(coeff,end,lo,hi):
        A.append(np.r_[coeff.ravel(),end]);lb.append(lo);ub.append(hi)
    for group in range(shape[0]):
        for i in range(n):
            eq=np.zeros(shape);eq[group,i]=1;constraint(eq,0,1,1)
    for s in range(ns):
        for col,end,lo,hi in ((0,-1,base[s,0],np.inf),(1,0,-np.inf,base[s,1]//2),(2,0,-np.inf,base[s,2])):
            a=np.zeros(shape);a[0 if shared else s]=m[s,:,:,col];constraint(a,end,lo,hi)
    costs=np.r_[np.zeros(variables),-1]
    res=milp(costs,integrality=np.ones(variables+1),bounds=Bounds(np.r_[np.zeros(variables),-n],np.r_[np.ones(variables),n]),
             constraints=LinearConstraint(np.array(A),lb,ub),options={"mip_rel_gap":0.})
    if res.status==2:return None
    if not res.success:raise RuntimeError(res.message)
    idx=np.rint(res.x[:-1]).reshape(shape).argmax(axis=2);t=[]
    for s in range(ns):
        selected=m[s,np.arange(n),idx[0 if shared else s]].sum(axis=0)
        assert 2*selected[1]<=base[s,1] and selected[2]<=base[s,2]
        t.append(selected.tolist())
    gain=int(np.rint(res.x[-1]));assert min(x[0]-b[0] for x,b in zip(t,base))==gain
    return dict(max_common_gain=gain,witness=t)


def run(root,role):
    rows=records(root,role);out=root/ROOT/STUDY;groups={}
    for p in sorted(set(r["panel"] for r in rows)):
        ss=[sorted((r for r in rows if r["panel"]==p and r["seed"]==s),key=lambda r:r["id"]) for s in SEEDS]
        assert [r["id"] for r in ss[0]]==[r["id"] for r in ss[1]]
        m=np.array([[r["matrix"] for r in rr] for rr in ss])
        base=np.array([[r["original"] for r in rr] for rr in ss]).sum(axis=1)
        change=m[:,:,1,0]-m[:,:,0,0];groups[p]=dict(n=len(ss[0]),control=base.tolist(),
            shared=integer_bound(m,base,True),per_state=integer_bound(m,base,False),arms=m.sum(axis=1).tolist(),
            continue_fixes=(change>0).sum(axis=1).tolist(),continue_losses=(change<0).sum(axis=1).tolist(),
            fixes_both=int(np.all(change>0,axis=0).sum()),losses_both=int(np.all(change<0,axis=0).sum()))
    atomic(out/role/"FRONTIER.json",dict(independent=False,receipts=hash_file(out/role/"RECEIPTS.json"),by_panel=groups,
        scope="Label-informed upper bound at two simultaneous token constraints. Evidence comes from common Original70 prefixes before regrouping. Shared enforces the same action per question across seeds; per_state permits separate decisions. Cost and accuracy witnesses are tied among optimal solutions."))
    print({p:(z["shared"],z["per_state"]) for p,z in groups.items()})


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),sys.argv[2])
