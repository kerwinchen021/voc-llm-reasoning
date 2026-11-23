"""Freeze an early numeric-confidence policy on SciQ and examine reachability on ARC development."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from collect_sciq_word_reviews import register
from freeze_margin_stop import report
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def arrays(rows,ids,seeds,cap):
    early=np.array([[rows[k,s]['caps'][str(cap)]['metrics']['0.5']['vector'] for k in ids] for s in seeds])
    co=np.array([[rows[k,s]['original'] for k in ids] for s in seeds])
    margins=[]
    for s in seeds:
        ms=[]
        for k in ids:
            r=rows[k,s];z=np.sort(np.array(r['caps'][str(cap)]['scores'])-.5*np.array(r['prior']))
            ms.append(z[-1]-z[-2])
        margins.append(ms)
    return early,co,np.array(margins)


def apply(e,co,margins,cut):
    buy=margins<cut
    v=e.copy();v[buy,0]=co[buy,0];v[buy,1:]+=co[buy,1:]
    return v,buy


def oracle(e,co):
    # One subset shared across seeds; cap selector made in advance but purchased probe always billed.
    delta=co.copy();delta[:,:,0]-=e[:,:,0];spend=e.sum(axis=1);ref=co.sum(axis=1)
    mat=np.vstack([delta[:,:,f] for f in [0,1,2]]);n=e.shape[1]
    hi=np.r_[np.full(2,np.inf),ref[:,1]//2-spend[:,1],ref[:,2]-spend[:,2]]
    lo=np.r_[ref[:,0]+1-spend[:,0],np.full(4,-np.inf)]
    r=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(mat,lo,hi))
    if r.status==2:return None
    assert r.success;buy=np.rint(r.x).astype(bool);v=e.copy();v[:,buy]+=delta[:,buy];s=v.sum(axis=1)
    assert np.all(s[:,0]>ref[:,0]) and np.all(2*s[:,1]<=ref[:,1]) and np.all(s[:,2]<=ref[:,2])
    return dict(n_original=int(buy.sum()),totals=s.tolist())


def run(root):
    e=study_dir(root)/'mixed-budget/extra-source/expression-adapter';parent=e/'science-prefix';out=parent/'purchase';out.mkdir(exist_ok=True)
    reg=register(out/'REGISTRATION.json',dict(code=hash_file(Path(__file__)),matrix=hash_file(parent/'AUDIT.json'),
        scope='Use only 26 SciQ development questions to pick an up-front native token cap and a threshold on the calibrated numerical margin. All queries pay full early read. Low margin re-runs intact Original70 from scratch, pays all inputs and all abandoned generation. Maximize worst source accuracy improvement subject to half generation and total <=original, then prefer lower generation. Freeze before transferring to exposed ARC-Challenge23 and Easy7. In each diagnostic also compute label-aware feasibility of the same fallback subset for both seeds for each cap, never export oracle IDs or fit on them. Distinguish perfect-control ceiling.'))
    a=read(parent/'AUDIT.json');seeds=a['seeds'];rows={p:{} for p in a['panels']}
    for name,h in a['receipts'].items():
        f=parent/name;assert hash_file(f)==h
        panel=next(p for p in rows if name.startswith(p+'-'));s=int(f.stem.split('-')[-1])
        for k,r in read(f)['rows'].items():rows[panel][k,s]=r
    results={}
    for panel in ('SciQ','ARC-Challenge','ARC-Easy'):
        rec=rows[panel];ids=sorted({k for k,s in rec});best=None;ceilings={};grid=[]
        for c in (0,64,128,192,256):
            ea,co,margin=arrays(rec,ids,seeds,c);base=co.sum(axis=1);ceilings[c]=oracle(ea,co)
            if panel=='SciQ':
                for t in [-1.,*np.quantile(margin,[.1,.2,.3,.4,.5,.6,.7,.8,.9])]:
                    v,buy=apply(ea,co,margin,t);z=v.sum(axis=1)
                    key=(max(0,(2*z[:,1]/base[:,1]).max()-1,(z[:,2]/base[:,2]).max()-1),-min(z[:,0]-base[:,0]),-sum(z[:,0]),sum(z[:,1]))
                    if best is None or key<best[0]:best=(key,c,float(t))
                    grid.append(dict(cap=c,cut=t,totals=z.tolist()))
        if panel=='SciQ':register(out/'FROZEN.json',dict(registration=reg,cap=best[1],cut=best[2]))
        fixed=read(out/'FROZEN.json');ea,co,margin=arrays(rec,ids,seeds,fixed['cap']);v,buy=apply(ea,co,margin,fixed['cut'])
        results[panel]=dict(n=len(ids),result=report(v,co),original_purchases=buy.sum(axis=1).tolist(),oracle=ceilings,source_grid=grid)
    atomic(out/'AUDIT.json',dict(registration=reg,frozen=hash_file(out/'FROZEN.json'),seeds=seeds,panels=results))
    print(fixed['cap'],fixed['cut'],{k:r['result']['totals'] for k,r in results.items()})


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
