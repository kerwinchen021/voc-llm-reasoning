"""Exact hindsight headroom for purchasing an Original70 restart after the first draw."""
from pathlib import Path
import sys

import numpy as np

from audit_action_training_menu import upper_bound
from fit_first_short_recourse import mmlu
from fit_sequential_short_vote import load as arc_rows
from mmlupro_blind_option_vectors import atomic
import portable_voc

SEEDS=(103303,103307)


def evaluate(rows):
    by_seed={s:{r["id"]:r for r in rows if r["seed"]==s} for s in SEEDS}
    ids=sorted(by_seed[SEEDS[0]])
    assert len(rows)==2*len(ids) and set(ids)==set(by_seed[SEEDS[1]])
    short=np.asarray([[by_seed[s][i]["short"] for i in ids] for s in SEEDS])
    control=np.asarray([[by_seed[s][i]["control"] for i in ids] for s in SEEDS])
    restart=control.copy()
    restart[:,:,1:]+=short[:,:,1:]
    values=np.stack([short,restart],axis=2)
    shared=upper_bound(values,control.sum(axis=1),("accept_first","restart"))
    individual={}
    for j,s in enumerate(SEEDS):
        # In this two-action menu, only wrong-to-right restarts improve the
        # objective. All such restarts contribute exactly one additional hit.
        recover=np.flatnonzero((control[j,:,0]==1)&(short[j,:,0]==0))
        ordered=sorted(recover,key=lambda i:(control[j,i,1],control[j,i,2],ids[i]))
        used=int(short[j,:,1].sum())
        budget=int(control[j,:,1].sum()//2);assert used<=budget
        picked=[]
        for i in ordered:
            if used+control[j,i,1]>budget:break
            picked.append(i);used+=int(control[j,i,1])
        required=int(control[j,:,0].sum()-short[j,:,0].sum()+1)
        min_cost=None if required>len(ordered) else int(short[j,:,1].sum()+sum(control[j,i,1] for i in ordered[:max(0,required)]))
        individual[s]=dict(n=len(ids),all_rescues=len(recover),all_regressions=int(((control[j,:,0]==0)&(short[j,:,0]==1)).sum()),
            budget=budget,control_correct_gen_total=control[j].sum(axis=0).tolist(),first_correct_gen_total=short[j].sum(axis=0).tolist(),
            optimum_correct=int(short[j,:,0].sum()+len(picked)),gen_at_optimum=used,restarts=len(picked),
            minimum_generated_to_beat_control=min_cost,minimum_restarts_to_beat_control=max(0,required) if min_cost is not None else None)
    return dict(shared_by_question=shared,state_specific=individual)


def run(root):
    study=root/"first-short-transfer-development";arc,arcsha=arc_rows(root)
    arc=[dict(id=r["id"],seed=r["seed"],short=r["first"][0],control=r["control"]) for r in arc]
    out={s:evaluate(mmlu(root,s)) for s in ("old","fresh")}
    for p in ("ARC-Easy","ARC-Challenge"):
        out[p]=evaluate([r for r in arc if r["id"].startswith("arc:"+p+":")])
    audit=study/"AUDIT.json"
    atomic(study/"RECOURSE_CEILING.json",dict(independent=False,source_sha256=portable_voc.hash_file(audit),arc_sha256=arcsha,
           by_panel=out,runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Hindsight only. Pay first draw on every state and entire Original70 when restarting. Shared-by-question optimum uses a single action for both seeds of a question. State-specific optimum may choose differently for every realized outcome. Original70 restarts use archived full-batch rows; rebatched deployment may differ."))
    for name,v in out.items():
        print(name,v["shared_by_question"]["worst_gain"],[(r["optimum_correct"],r["minimum_restarts_to_beat_control"],r["minimum_generated_to_beat_control"],r["budget"]) for r in v["state_specific"].values()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
