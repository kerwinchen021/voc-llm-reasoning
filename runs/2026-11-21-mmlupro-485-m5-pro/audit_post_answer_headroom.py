"""Bound post-answer restarts before fitting any new fallback rule; charge the sunk answer."""
from pathlib import Path
import sys

import numpy as np
from audit_range_fallback import solve
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def check(rows):
    keys=sorted(rows)
    primary=np.array([[rows[k][str(seed)]["short"] for k in keys] for seed in SEEDS])
    original=np.array([[rows[k][str(seed)]["original"] for k in keys] for seed in SEEDS])
    control=original.sum(axis=1);paid=original.copy();paid[:,:,1:]+=primary[:,:,1:]
    # A deterministic accepted program is terminal. Keep its outcome and do not permit a restart.
    for i,k in enumerate(keys):
        if rows[k]["accepted"]:paid[:,i,:]=primary[:,i,:]
    common=solve(primary,paid,control,control[:,0]+1)
    # With perfect state-specific information, the constraints separate by seed.
    # Repeat each seed in the existing shared solver, preserving exactly its budget and goal.
    per_seed=[]
    for j in range(2):
        replicate=lambda a:np.repeat(a[j:j+1],2,axis=0)
        per_seed.append(solve(replicate(primary),replicate(paid),replicate(control),replicate(control)[:,0]+1))
    return dict(n=len(keys),primary=primary.sum(axis=1).tolist(),control=control.tolist(),shared=common,state_oracle=per_seed)


def run(root):
    split=root/ROOT/REL;study=split/"common-menu";prog=study/"program-check"
    source=read(study/"TRAINING.json")["rows"]
    math=read(prog/"paired/AUDIT.json")["rows"];pred=read(prog/"RESULT.json")["rows"]
    panels={}
    for k,r in {**source,**math}.items():
        accepted=k in math and bool(pred[k]["answer"])
        panel="math24" if k in math else r["group"]
        panels.setdefault(panel,{})[k]=dict(accepted=accepted,**{s:dict(short=v["program"] if accepted else v["64.160"],original=v["original"]) for s,v in r["states"].items()})
    raw=read(split/"source-q/alternatives/AUDIT.json")
    for panel,qs in raw["rows"].items():
        for k,ss in qs.items():
            p=pred[k];accepted=panel=="MathQA" and bool(p["answer"])
            panels.setdefault(panel,{})[k]=dict(accepted=accepted,**{s:dict(short=[p["correct"],p["gen"],p["gen"]+p["question_tokens"]] if accepted else v[0],original=v[2]) for s,v in ss.items()})
    report={p:check(rows) for p,rows in panels.items()}
    atomic(prog/"PAID_RESTART_BOUND.json",dict(source=hash_file(study/"TRAINING.json"),math=hash_file(prog/"paired/AUDIT.json"),
        development=hash_file(split/"source-q/alternatives/AUDIT.json"),by_panel=report,
        scope="Complete 64 reasoning plus 160 answer is fully paid before any Original70 restart. Five-option accepted arithmetic programs return immediately and cannot restart. Exact label-informed upper bounds: one decision per question common to both seeds, and separately one decision per seed. Require at least one extra correct in each seed, half generated tokens, no increase in complete total. No independent questions."))
    print({p:(r["shared"] is not None,[x is not None for x in r["state_oracle"]]) for p,r in report.items()})

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
