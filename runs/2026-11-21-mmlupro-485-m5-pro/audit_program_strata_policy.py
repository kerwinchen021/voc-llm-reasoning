"""Replay the previously frozen entry Q and independently metered arithmetic returns on new source pairs."""
from pathlib import Path
import sys
import numpy as np
from audit_allocation_extended_menu import feasible
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL,ACTIONS
from fit_common_menu_q import choose,predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    study=root/ROOT/REL/"common-menu";folder=study/"program-check";pair=folder/"paired"
    model=read(study/"FROZEN.json")
    raw=read(pair/"AUDIT.json")
    for name,h in raw["receipts"].items():assert hash_file(pair/name)==h
    pred=read(folder/"RESULT.json")["rows"]
    rows=raw["rows"];ids=sorted(rows);qs=[rows[k]["question"] for k in ids]
    groups=[rows[k]["group"] for k in ids]
    weights=np.array([groups.count(g) for g in groups],float)
    population=read(pair/"REGISTRATION.json")["screen"]["eligible"]
    weights=np.array([population[g] for g in groups])/weights
    assert abs(weights.sum()-96)<1e-9
    p=predict(model["model"],qs);choice=choose(p,model["price"],qs)
    original=np.array([[rows[k]["states"][str(s)]["original"] for s in SEEDS] for k in ids])
    candidate=np.array([[rows[k]["states"][str(s)][ACTIONS[c]] for s in SEEDS] for k,c in zip(ids,choice,strict=True)])
    replaced=candidate.copy()
    for i,k in enumerate(ids):
        if pred[k]["answer"]:
            replaced[i]=[rows[k]["states"][str(s)]["program"] for s in SEEDS]
    weighted=lambda a:np.einsum("i,isj->sj",weights,a).tolist()
    base=original.sum(axis=0)
    q_or_original=np.stack([replaced,original],axis=1)
    ceiling=feasible(q_or_original,np.zeros(len(ids),int),base,base[:,0]+1)
    live=read(study/"live/VERIFIED.json")["by_panel"]
    dev={}
    for panel,ss in live.items():
        dev[panel]={}
        for seed,z in ss.items():
            changes=[];all_cost=[]
            for r in z["rows"]:
                v=pred[r["id"]]
                if v["answer"]:
                    cs=[v["correct"],v["gen"],v["gen"]+v["question_tokens"]]
                    changes.append(int(cs[0])-int(r["candidate"][0]))
                else:cs=r["candidate"]
                all_cost.append(cs)
            dev[panel][seed]=dict(candidate=np.sum(all_cost,axis=0).tolist(),base=z["candidate"],original=z["original"],
                improved=changes.count(1),harmed=changes.count(-1))
    result=dict(training=hash_file(pair/"AUDIT.json"),development=hash_file(study/"live/VERIFIED.json"),program=hash_file(folder/"RESULT.json"),
        counts=np.bincount(choice,minlength=4).tolist(),sample={tag:a.sum(axis=0).tolist() for tag,a in
            (("original",original),("frozen_q",candidate),("program_first",replaced))},
        estimated_population={tag:weighted(a) for tag,a in (("original",original),("frozen_q",candidate),("program_first",replaced))},
        original_replacement_ceiling=ceiling,dev=dev,
        scope="Raw 24 training questions and stratified estimates for their 96-question parent. Multipliers are 20/8 accepted and 76/16 abstained. Replay uses pre-existing frozen Q and exact per-question measured arms. Conservative symbolic charge counts query tokens plus emitted canonical answer. End-to-end combined-policy latency unmeasured; original and both generative arms have actual same-window times. Ceiling may use labels.")
    atomic(pair/"TRANSFER.json",result);print(result["sample"],result["original_replacement_ceiling"],result["counts"])

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
