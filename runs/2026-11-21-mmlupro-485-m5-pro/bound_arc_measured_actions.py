"""Upper bound using all six measured ARC actions with a shared or state-specific lookup."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer
import portable_voc

NAMES=("adaptive_numeric","original_at_gate","original70","short_vote","visible96","native192","natural48")


def solve(data,shared):
    seeds,n,arms,_=data.shape
    layers=1 if shared else seeds
    width=layers*n*arms;constraints=[];lo=[];hi=[]
    for k in range(layers*n):
        a=np.zeros(width+1);a[k*arms:(k+1)*arms]=1
        constraints.append(a);lo.append(1);hi.append(1)
    for s in range(seeds):
        start=0 if shared else s*n*arms;sub=slice(start,start+n*arms)
        a=np.zeros(width+1);a[sub]=2*data[s,:,:,1].ravel();constraints.append(a);lo.append(-np.inf);hi.append(data[s,:,2,1].sum())
        a=np.zeros(width+1);a[sub]=-data[s,:,:,0].ravel();a[-1]=1;constraints.append(a);lo.append(-np.inf);hi.append(-data[s,:,2,0].sum())
    sol=milp(np.r_[np.zeros(width),-1],integrality=np.ones(width+1),
             bounds=Bounds(np.r_[np.zeros(width),-n],np.r_[np.ones(width),n]),
             constraints=LinearConstraint(np.array(constraints),lo,hi),options={"mip_rel_gap":0.})
    assert sol.success and sol.mip_gap==0
    selected=np.rint(sol.x[:-1]).astype(int).reshape(layers,n,arms)
    scores=(data*selected[:,:,:,None]).sum(axis=(1,2));control=data[:,:,2,:].sum(axis=1)
    assert np.all(selected.sum(axis=-1)==1) and np.all(2*scores[:,1]<=control[:,1])
    gain=int(min(scores[:,0]-control[:,0]));assert gain==round(sol.x[-1])
    return dict(worst_seed_gain=gain,correct=scores[:,0].tolist(),generated=scores[:,1].tolist(),control=control.tolist(),
                witness_action_counts=selected.sum(axis=1).tolist())


def run(root):
    folders=[root/n for n in ("native-thinking-end-development","arc-original-action-at-gate","arc-short-vote-development","arc-option-visibility-development","arc-contiguous-development","arc-short-final-development")]
    audits=[read(f/"AUDIT.json") for f in folders]
    by_panel=defaultdict(lambda:defaultdict(dict))
    ds=root/"arc-author-train-numeric-development"
    gold={v["id"]:v for f in ds.glob("cohort-*.jsonl") for v in map(json.loads,f.read_text().splitlines())}
    for name in audits[0]["receipts"]:
        g,t,orig,vis,native,last=[checked_batch(f/"batches"/name,a["receipts"][name]) for f,a in zip(folders,audits,strict=True)]
        vote=orig["arms"]["vote"];control=orig["arms"]["original70"]
        paid={r["problem_id"]:(r["output_tokens"],r["input_tokens_submitted"]) for r in (vote["fallback"] or {"rows":[]})["rows"]}
        group=name.rsplit("-",2)[0]
        total=0
        for e,a,c,v,s,m,f in zip(g["rows"],t["rows"],control["rows"],vote["rows"],vis["rows"],native["rows"],last["rows"],strict=True):
            q=e["id"]
            assert all(x["id"]==q for x in (a,v,s,m,f)) and q==c["problem_id"]
            fg,fs=paid.get(q,(0,0));cost=sum(d["gen"] for d in v["draws"])+fg;total+=cost
            sub=sum(d["sub"] for d in v["draws"])+fs
            hit=grade_answer(f["answer"],gold[q]["answer"],gold[q]["grader"]).correct
            by_panel[group][e["seed"]][q]=[(e["correct"],e["gen"],e["gen"]+e["sub"]),(a["correct"],a["generated"],a["generated"]+a["submitted"]),(c["correct"],c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]),
                    (v["correct"],cost,cost+sub),(s["correct"],s["generated"],s["generated"]+s["submitted"]),(m["correct"],m["gen"],m["gen"]+m["sub"]),(hit,f["gen"],f["gen"]+f["sub"])]
        assert total==vote["generated"]
    results={}
    for panel,rows in by_panel.items():
        ids=sorted(rows[103303]);assert rows[103303].keys()==rows[103307].keys()
        data=np.asarray([[rows[s][q] for q in ids] for s in (103303,103307)],dtype=int)
        results[panel]=dict(shared=solve(data[:,:,:,:2],True),per_state=solve(data[:,:,:,:2],False))
    atomic(folders[1]/"MULTI_ACTION_BOUND.json",dict(actions=NAMES,by_panel=results,case_values=by_panel,case_fields=["correct","generated","total"],independent=False,
        source_sha256={f.name:portable_voc.hash_file(f/"AUDIT.json") for f in folders},runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Optimistic oracle upper bound selecting ONE complete action with advance knowledge of each outcome and its cost; no earlier observation is free on a sequential policy. Original70 included as an action. Frozen trajectories; rebatched live costs and outputs may differ. Witness is one optimal solution, not a deployed rule."))
    print(results)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
