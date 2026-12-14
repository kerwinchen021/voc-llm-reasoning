"""Compare post-draft action menus at half of each seed's Original70 generation count."""
from pathlib import Path
import sys

import numpy as np

from audit_action_training_menu import upper_bound
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer
import portable_voc


def individual(v, control, ids):
    out={}
    for s,seed in enumerate((103303,103307)):
        vals=v[s];budget=control[s,1]//2
        chosen=vals[:,:,1].argmin(axis=1)
        costs=vals[np.arange(len(ids)),chosen,1]
        hits=vals[np.arange(len(ids)),chosen,0]
        remaining=int(budget-costs.sum());assert remaining>=0
        upgrades=[]
        for i in np.flatnonzero(hits==0):
            valid=vals[i,:,0]==1
            if valid.any():upgrades.append((int(vals[i,valid,1].min()-costs[i]),i))
        correct=int(hits.sum());spent=int(costs.sum())
        for delta,i in sorted(upgrades):
            if delta>remaining:break
            remaining-=delta;spent+=delta;correct+=1
        out[str(seed)]=dict(max_correct=correct,budget=int(budget),generated_at_max=spent)
    return out


def run(root):
    sources,hashes=prepare(root)
    out=root/"first-short-repair-development";audit=read(out/"AUDIT.json")
    menus={}
    names=["first","restart_original","paid_repair"]
    for panel,batches in sources.items():
        rows={103303:{},103307:{}}
        for f,batch in batches.items():
            result=checked_batch(out/panel/f,audit["receipts"][panel][f])
            for (q,d,c),r in zip(batch,result["rows"],strict=True):
                assert (q["id"],c["seed"])==(r["id"],r["seed"])
                def hit(s):return int(grade_answer(r"\boxed{"+s+"}",q["answer"],q["grader"]).correct)
                a=r["repair"];sc=hit(d["value"])
                short=[sc,d["gen"],d["gen"]+d["sub"]]
                ctrl=[int(c["correct"]),c["output_tokens"],c["input_tokens_submitted"]+c["output_tokens"]]
                restart=[ctrl[0],short[1]+ctrl[1],short[2]+ctrl[2]]
                repair=[hit(a["value"]),short[1]+a["gen"],short[2]+a["gen"]+a["sub"]] if a else short
                rows[r["seed"]][r["id"]]=(short,restart,repair,ctrl)
        keys=sorted(rows[103303]);assert set(keys)==set(rows[103307])
        vals=np.array([[rows[s][k] for k in keys] for s in (103303,103307)])
        ctrl=vals[:,:,3,:].sum(axis=1);results={}
        for n in (2,3):
            v=vals[:,:,:n,:]
            results[str(n)]=dict(shared=upper_bound(v,ctrl,names[:n]),per_state=individual(v,ctrl,keys))
        menus[panel]=dict(control=ctrl.tolist(),menus=results)
    atomic(out/"MENU_CEILING.json",dict(independent=False,source=portable_voc.hash_file(out/"AUDIT.json"),original=hashes,
        fields=["correct","generated","total"],actions=names,by_panel=menus,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Upper bounds on observed archived outcomes, with full first draw, paid repair and actual input resubmissions. Compare menu with and without new repair. Shared action uses identical decision for a question on both seeds, given their outcomes. Per-state may exploit individual outcomes. No learned claim."))
    for panel,v in menus.items():print(panel,[(k,r["shared"]["worst_gain"],[s["max_correct"] for s in r["per_state"].values()]) for k,r in v["menus"].items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
