"""Before fitting a gate, check paid pre-answer evidence as an Original70 prioritization signal."""
from pathlib import Path
import sys
import numpy as np
from audit_allocation_extended_menu import feasible
from audit_range_fallback import solve
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL,ACTIONS
from collect_sciq_word_reviews import bind
from fit_common_menu_q import predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import lines


def ranking(values,delta):
    positive=np.all(delta>0,axis=1)
    pairs=values[positive,None]-values[None,~positive]
    auc=float(np.mean((pairs>0)+.5*(pairs==0))) if pairs.size else None
    return dict(positive_both=int(positive.sum()),auc=auc)


def inspect(bank,model,probes,program):
    keys=sorted(bank);qs=[bank[k]["question"] for k in keys]
    available=list(bank[keys[0]]["states"][str(SEEDS[0])]);available=[a for a in ACTIONS if a in available]
    ix=[ACTIONS.index(a) for a in available]
    pred=predict(model["model"],qs)
    utility=(pred[:,:,0]-model["price"]*pred[:,:,1])[:,ix]
    default=utility[:,:-1].argmax(axis=1)
    costs=np.array([[[bank[k]["states"][str(s)][a] for s in SEEDS] for a in available] for k in keys])
    original=costs[:,-1].sum(axis=0)
    prog=np.array([k in program and program[k]["panel"] in ("new-math-training","MathQA") and bool(program[k]["answer"]) for k in keys])
    # This is the conservative physically executable case: fixed16 may repeat its two original letter reads.
    billed=costs.copy()
    for i,k in enumerate(keys):
        if prog[i]:
            p=program[k];billed[i,:,:]=[p["correct"],p["gen"],p["gen"]+p["question_tokens"]]
        else:billed[i,:,:,1:]+=[probes[k]["gen"],probes[k]["total"]]
    idx=np.arange(len(keys));baseline=billed[idx,default];long=billed[:,-1]
    common=solve(baseline.transpose(1,0,2),long.transpose(1,0,2),original,original[:,0]+1)
    all_actions=feasible(billed,default,original,original[:,0]+1)
    eligible=np.where(~prog)[0];gains=(long-baseline)[eligible,:,0]
    f=np.array([probes[keys[i]]["features"] for i in eligible])
    scores={"lower_margin":-f[:,1],"rotation_disagreement":f[:,4],"q_gain":(utility[:,-1]-utility[idx,default])[eligible]}
    reports={}
    for name,score in scores.items():
        order=eligible[np.argsort(-score,kind="stable")];best=None;feasible_counts=[]
        for n in range(len(order)+1):
            arr=baseline.copy();arr[order[:n]]=long[order[:n]];total=arr.sum(axis=0)
            if np.any(2*total[:,1]>original[:,1]) or np.any(total[:,2]>original[:,2]):continue
            gain=total[:,0]-original[:,0];key=(int(min(gain)),int(sum(gain)),-n)
            feasible_counts.append(n)
            if best is None or key>best[0]:best=(key,n,total.tolist())
        reports[name]=dict(**ranking(score,gains),best=best[1:] if best is not None else None,affordable=feasible_counts)
    return dict(n=len(keys),program_terminal=int(sum(prog)),preferred_short=baseline.sum(axis=0).tolist(),original=original.tolist(),
        shared_original_only=common,shared_full_menu=all_actions,signals=reports)


def run(root):
    split=root/ROOT/REL;study=split/"common-menu";early=study/"early-probe"
    probes=read(early/"AUDIT.json")["rows"];policy=read(study/"FROZEN.json")
    fixed_path,_,_,_=bind(root);fixed=read(fixed_path/"resume16-live/AUDIT.json")["paired"]
    all_q={q["id"]:q["question"] for q in lines(split.parent/"prospective-math/cohort.jsonl")}
    for _,qs,_,_,_ in panels(root,fixed_path).values():all_q.update({q["id"]:q["question"] for q in qs})
    groups={}
    for k,r in read(study/"TRAINING.json")["rows"].items():groups.setdefault(r["group"],{})[k]=r
    groups["math24"]=read(study/"program-check/paired/AUDIT.json")["rows"]
    for group,ss in read(split/"source-q/alternatives/AUDIT.json")["rows"].items():
        group_rows={}
        for k,states in ss.items():
            vals={}
            for seed,v in states.items():
                vals[seed]=dict(zip(ACTIONS[1:],v,strict=True))
                if group in fixed:vals[seed]["fixed16"]=fixed[group][seed][k][1::2]
            group_rows[k]=dict(question=all_q[k],states=vals)
        groups[group]=group_rows
    program=read(study/"program-check/RESULT.json")["rows"]
    reports={name:inspect(rows,policy,probes,program) for name,rows in groups.items()}
    atomic(early/"RANKS.json",dict(probes=hash_file(early/"AUDIT.json"),model=hash_file(study/"FROZEN.json"),by_panel=reports,
        scope="Diagnostic. Accepted five-option programs terminate before a probe. Other entries pay two score tokens and both submitted prompts. Even fixed16 is conservatively charged a second pair of reads. Compare lower two-rotation margin, L1 disagreement and frozen Q score for full Original70 over its preferred cheap action. Per-panel cutoff chosen in hindsight only; same question choice for both seeds. Conditional AUC targets strict improvement on both seeds. No new fit or independent test."))
    for name,r in reports.items():print(name,r["shared_original_only"] is not None,r["shared_full_menu"] is not None,[(k,v["auc"],v["best"][0] if v["best"] else None) for k,v in r["signals"].items()])

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
