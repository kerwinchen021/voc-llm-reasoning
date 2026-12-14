"""Check the best possible correctness with the measured numeric and full-Q actions."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
import portable_voc


def best(data,sharing):
    # Each binary decision chooses the full Q action or the cheap numeric answer.
    seeds,n,_=data.shape
    cheap=data[:,:,:2];full=data[:,:,2:4];control=data[:,:,4:]
    delta=full-cheap
    width=n if sharing else seeds*n
    limits=[];rows=[]
    for s in range(seeds):
        loc=slice(0,n) if sharing else slice(s*n,(s+1)*n)
        cost=np.zeros(width+1);cost[loc]=2*delta[s,:,1]
        limits.append(int(control[s,:,1].sum()-2*cheap[s,:,1].sum()));rows.append(cost)
        gain=np.zeros(width+1);gain[loc]=-delta[s,:,0];gain[-1]=1
        limits.append(int(cheap[s,:,0].sum()-control[s,:,0].sum()));rows.append(gain)
    result=milp(c=np.r_[np.zeros(width),-1],integrality=np.ones(width+1),bounds=Bounds(np.r_[np.zeros(width),-n],np.r_[np.ones(width),n]),
                constraints=LinearConstraint(np.stack(rows),-np.inf,limits),options={"mip_rel_gap":0.})
    assert result.success and result.mip_gap==0
    bits=np.rint(result.x[:-1]).astype(int)
    mask=np.broadcast_to(bits,(seeds,n)) if sharing else bits.reshape(seeds,n)
    chosen=cheap+delta*mask[:,:,None];summed=chosen.sum(axis=1);ref=control.sum(axis=1)
    assert np.all(2*summed[:,1]<=ref[:,1]) and int(np.min(summed[:,0]-ref[:,0]))==round(result.x[-1])
    return dict(maximum_worst_seed_gain=round(result.x[-1]),witness_correct=summed[:,0].tolist(),witness_generated=summed[:,1].tolist(),
                original_correct=ref[:,0].tolist(),original_generated=ref[:,1].tolist(),witness_full_per_seed=mask.sum(axis=1).tolist())


def run(root):
    folders=[root/x for x in ("native-thinking-end-development","arc-original-action-at-gate","arc-short-vote-development")]
    audits=[read(p/"AUDIT.json") for p in folders];banks=defaultdict(lambda:defaultdict(dict))
    for name in audits[0]["receipts"]:
        panel=name.rsplit("-",2)[0]
        b=[checked_batch(p/"batches"/name,a["receipts"][name]) for p,a in zip(folders,audits,strict=True)]
        for e,f,c in zip(b[0]["rows"],b[1]["rows"],b[2]["arms"]["original70"]["rows"],strict=True):
            assert e["id"]==f["id"]==c["problem_id"] and e["seed"]==f["seed"]==c["seed"]
            banks[panel][e["seed"]][e["id"]]=[e["correct"],e["gen"],f["correct"],f["generated"],c["correct"],c["output_tokens"]]
    out={}
    for panel,seeds in banks.items():
        assert seeds[103303].keys()==seeds[103307].keys()
        ids=sorted(seeds[103303]);data=np.asarray([[seeds[s][k] for k in ids] for s in (103303,103307)],dtype=int)
        out[panel]=dict(n=len(ids),shared_question=best(data,True),seed_specific=best(data,False))
    atomic(folders[1]/"ORACLE_BOUND.json",dict(by_panel=out,independent=False,source_sha256={p.name:portable_voc.hash_file(p/"AUDIT.json") for p in folders},
        runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Optimize with known outcomes under half the Original70 generated-token budget separately for each seed. Recorded action trajectories and batch contexts held fixed. Upper bound only for these two actions in this replay. No deployable selector and no measured wall time."))
    print(out)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
