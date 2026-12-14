"""Bound what the measured actions could deliver under both seed budgets, with shared choices."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer

SEEDS=(103303,103307)


def optimize(arms,original):
    # arms axes: seed, question, action, [correct, generated, total]
    _,n,a,_=arms.shape
    variables=n*a
    matrix=list(np.repeat(np.eye(n),a,axis=1))
    lo=[1.]*n;hi=lo.copy()
    for s in range(2):
        for k,ceiling in [(1,original[s,1]//2),(2,original[s,2])]:
            matrix.append(arms[s,:,:,k].ravel());lo.append(-np.inf);hi.append(ceiling)
    solved={}
    for target in range(1,int(n-min(original[:,0]))+1):
        m=matrix+[arms[s,:,:,0].ravel() for s in range(2)]
        lower=lo+[original[s,0]+target for s in range(2)]
        upper=hi+[np.inf,np.inf]
        # First minimize the number of subjects assigned an alternative, then
        # minimize generated tokens. All feasible spend is below the multiplier.
        change=np.ones((n,a));change[:,0]=0
        c=change.ravel()*(sum(original[:,1])+1)+arms[:,:,:,1].sum(axis=0).ravel()
        res=milp(c,integrality=np.ones(variables),bounds=Bounds(np.zeros(variables),np.ones(variables)),
            constraints=LinearConstraint(np.array(m),lower,upper),options={"mip_rel_gap":0.0})
        if res.status==2:break
        if not res.success:raise RuntimeError(res.message)
        x=np.rint(res.x).astype(int).reshape(n,a)
        assert np.all(x.sum(axis=1)==1)
        z=(arms*x[None,:,:,None]).sum(axis=(1,2)).astype(int)
        assert np.all(z[:,0]-original[:,0]>=target) and np.all(2*z[:,1]<=original[:,1]) and np.all(z[:,2]<=original[:,2])
        solved[target]=dict(changed=int((change*x).sum()),prices=z.tolist(),counts=x.sum(axis=0).tolist())
    return solved


def run(root):
    study=root/"short-option-rotation-development"
    word=study/"mmlu-transfer/science-training/sciq/word-numbers"
    live=read(word/"resume16-live/AUDIT.json");sci=read(word/"development/VERIFIED.json");long=read(word/"deferred-final/AUDIT.json")
    arc=read(study/"live-complete/AUDIT.json")
    arc_meta=prepare(root)[0]["ARC-Challenge"]
    arc_early={str(s):{} for s in SEEDS}
    for name,h in arc["receipts"].items():
        raw=checked_batch(study/name,h)
        for e,(q,_,_) in zip(raw["rows"],arc_meta[Path(name).name],strict=True):
            assert q["id"]==e["id"]
            correct=int(grade_answer(r"\boxed{"+e["value"]+"}",q["answer"],q["grader"]).correct)
            arc_early[str(e["seed"])][e["id"]]=[correct,e["gen"],e["total"]]
    saved={}
    for panel in ("SciQ","ARC-Challenge"):
        byseed=[];original=[];matched=live["paired"][panel];keys=sorted(matched[str(SEEDS[0])])
        for s in map(str,SEEDS):
            assert sorted(matched[s])==keys
            block=[];orig=[]
            for k in keys:
                v=matched[s][k];orig.append(v[::2]);short=v[1::2]
                if panel=="SciQ":
                    e=sci["details"][s]["candidate"][k];d=long["paired"][s][k]
                    alts=[[e[j] for j in ("correct","gen","total")],short,[d[j] for j in ("correct","gen","total")]]
                else:alts=[arc_early[s][k],short]
                block.append(alts)
            byseed.append(block);original.append(np.sum(orig,axis=0))
        result=optimize(np.array(byseed),np.array(original))
        saved[panel]=dict(arms=["early","resume16"]+(["resume64"] if panel=="SciQ" else []),n=len(keys),
                           original=np.array(original).tolist(),max_worst_seed_gain=max(result,default=0),feasible=result)
    atomic(word/"resume16-live/MENU.json",dict(independent=False,runner=hash_file(Path(__file__)),
        source={k:hash_file(v) for k,v in dict(short=word/"resume16-live/AUDIT.json",long=word/"deferred-final/AUDIT.json",
            science=word/"development/VERIFIED.json",arc=study/"live-complete/AUDIT.json").items()},by_panel=saved,
        scope="Post-hoc joint oracle, using actual outcomes, generation and submitted+generated for one shared action per question across seeds. Require half of Original70 generation and at most its total tokens in each seed. Exact integer optimization, cold prior choice without extra probe charges. Measures action coverage, not deployment. No per-question latency claim."))
    print(saved)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
