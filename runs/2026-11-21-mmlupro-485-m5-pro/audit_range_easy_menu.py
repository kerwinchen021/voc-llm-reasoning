"""Determine which accuracy and budget pairs the archived Easy paths can actually cover."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT
from voc_baseline.grading import grade_answer


def best_fraction(arms,baseline,target):
    # Minimize the larger of the two generated/original ratios, with one assignment
    # per question, subject to both original total-token ceilings.
    _,n,a,_=arms.shape
    m=np.column_stack([np.repeat(np.eye(n),a,axis=1),np.zeros(n)]).tolist()
    lo=[1]*n;hi=[1]*n
    for s in range(2):
        for column,last,low,high in [(0,0,target[s],np.inf),(1,-baseline[s,1],-np.inf,0),(2,0,-np.inf,baseline[s,2])]:
            m.append([*arms[s,:,:,column].ravel(),last]);lo.append(low);hi.append(high)
    k=n*a
    res=milp(np.r_[np.zeros(k),1],integrality=np.r_[np.ones(k),0],bounds=Bounds(np.zeros(k+1),np.r_[np.ones(k),np.inf]),
             constraints=LinearConstraint(np.array(m),lo,hi),options={"mip_rel_gap":0.})
    if res.status==2:return None
    if not res.success:raise RuntimeError(res.message)
    selection=np.rint(res.x[:-1]).reshape(n,a).astype(int)
    actual=(arms*selection[None,:,:,None]).sum(axis=(1,2))
    assert np.all(selection.sum(axis=1)==1) and np.all(actual[:,0]>=target) and np.all(actual[:,2]<=baseline[:,2])
    frac=(actual[:,1]/baseline[:,1]).max()
    assert abs(frac-res.fun)<1.e-6
    return dict(fraction=frac,achieved=actual.tolist(),counts=selection.sum(axis=0).tolist())


def run(root):
    base=root/ROOT/"range-training-mixed";word=root/ROOT/"sciq/word-numbers";short=root/"short-option-rotation-development/mmlu-transfer/arc-all-short"
    inputs=[base/"live",word/"entry-q-live",word/"resume16-live",short]
    paths=[p/f for p,f in zip(inputs,["VERIFIED.json","VERIFIED.json","AUDIT.json","AUDIT.json"],strict=True)]
    audit=[read(p) for p in paths];data={}
    for name,(panel,qs,ctrl,_,_) in panels(root,word).items():
        if panel!="ARC-Easy":continue
        s=Path(name).stem.split("-")[-1];a,b,c,d=[checked_batch(p/name,r["receipts"][name])["rows"] for p,r in zip(inputs,audit,strict=True)]
        for q,orig,fixed in zip(qs,ctrl,c,strict=True):
            k=q["id"];assert k==fixed["id"]==orig["problem_id"]
            hit=lambda t:int(grade_answer(t,q["answer"],q["grader"]).correct)
            row=[[hit(v["text"]),v["gen"],v["total"]] for v in (a[k],b[k],fixed)]
            sh=d[k];row.append([hit(sh["answer"]),sh["gen"],sh["gen"]+sh["sub"]])
            row.append([hit((orig["raw"].get("answer") or {}).get("text","")),orig["output_tokens"],orig["input_tokens_submitted"]+orig["output_tokens"]])
            data.setdefault(s,{})[k]=row
    keys=sorted(data["103303"]);assert len(keys)==7 and keys==sorted(data["103307"])
    arms=np.array([[data[s][k] for k in keys] for s in ("103303","103307")]);base_sum=arms[:,:,-1,:].sum(axis=1)
    results={str(i)+"/"+str(j):best_fraction(arms,base_sum,np.array([i,j])) for i in (5,6,7) for j in (5,6,7)}
    atomic(base/"EASY_MENU.json",dict(source={str(p.relative_to(root)):hash_file(p) for p in paths},independent=False,
           arms=["Q170","Q138","fixed16","short","Original70"],baseline=base_sum.tolist(),frontier=results,
           scope="Seven exposed Easy prompts. Label-informed lower bound for shared ex-ante choices of five physically measured complete paths. Costs are from archived batching. No training selectors or publishing target IDs."))
    print("parity",results["6/7"],"ceiling-clipped",results["7/7"])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
