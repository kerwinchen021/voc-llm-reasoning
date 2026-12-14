"""Check if Original70 purchases identify gains and compare against random action assignments at matched cost."""
from pathlib import Path
import sys

import numpy as np
from audit_allocation_extended_menu import feasible
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import ACTIONS,REL
from collect_sciq_word_reviews import bind
from fit_common_menu_q import predict,choose
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import lines


def analyze(costs,selected,score,alternative):
    n=len(selected);idx=np.arange(n);a=costs[idx,selected].sum(axis=0);orig=costs[:,-1].sum(axis=0)
    gain=costs[:,-1,:,0]-costs[idx,alternative,:,0];bought=selected==costs.shape[1]-1
    good=np.all(gain>0,axis=1)
    pairs=int(good.sum()*(~good).sum())
    comparisons=score[good,None]-score[None,~good]
    auc=float(((comparisons>0).sum()+.5*(comparisons==0).sum())/pairs) if pairs else None
    # Match the number of assignments to each action within a panel in every permutation.
    rng=np.random.default_rng(19411);matched=[];unconditional=[]
    for _ in range(40):
        shuffled=selected[np.argsort(rng.random((1000,n)),axis=1)]
        total=costs[idx,shuffled].sum(axis=1)
        mask=np.all(abs(total[:,:,1:]/a[None,:,1:]-1)<=.025,axis=(1,2))
        matched.extend(total[mask,:,0].tolist());unconditional.extend(total[:,:,0].tolist())
    ranked=np.argsort(-score,kind="stable")
    best=None
    affordable=[]
    for count in range(n+1):
        trial=alternative.copy()
        trial[ranked[:count]]=costs.shape[1]-1
        metrics=costs[idx,trial].sum(axis=0)
        if np.all(2*metrics[:,1]<=orig[:,1]) and np.all(metrics[:,2]<=orig[:,2]):
            delta=metrics[:,0]-orig[:,0]
            affordable.append(count)
            key=(int(delta.min()),int(delta.sum()),-count)
            if best is None or key>best[0]:best=(key,count,metrics.tolist())
    restricted=np.stack([costs[idx,alternative],costs[:,-1]],axis=1)
    return dict(positive_original_score=int(sum(score>0)),highest_rank_affordable_counts=affordable,
        best_affordable_ranking=None if best is None else dict(count=best[1],metrics=best[2]),
        oracle_only_original_over_preferred_short=feasible(restricted,np.zeros(n,int),orig,orig[:,0]+1),
        questions=n,original_chosen=int(sum(bought)),oracle_beneficial_both=int(sum(good)),
        bought_beneficial_both=int(sum(bought&good)),paid_gain_vs_preferred_short=gain[bought].sum(axis=0).tolist(),
        missed_net_gain_if_all_unbought_restarted=gain[~bought].sum(axis=0).tolist(),auc_both=auc,
        strict=feasible(costs,selected,orig,orig[:,0]+1),match=feasible(costs,selected,orig,orig[:,0]),
        replay=a.tolist(),random_mean_hits=np.mean(unconditional,axis=0).tolist(),matched_random=len(matched),
        matched_random_mean_hits=np.mean(matched,axis=0).tolist() if matched else None,
        matched_random_at_least_both=float(np.mean(np.all(np.array(matched)>=a[:,0],axis=1))) if matched else None)


def run(root):
    split=root/ROOT/REL;out=split/"common-menu";model=read(out/"FROZEN.json")
    word,_,_,_=bind(root)
    all_q={q["id"]:q for q in lines(split.parent/"prospective-math/cohort.jsonl")}
    for _,qs,_,_,_ in panels(root,word).values():all_q.update({q["id"]:q for q in qs})
    fixed=read(word/"resume16-live/AUDIT.json")["paired"]
    native=read(split/"source-q/alternatives/AUDIT.json")["rows"]
    reports={}
    for panel,states in native.items():
        ids=sorted(states);questions=[all_q[k]["question"] for k in ids];pred=predict(model["model"],questions)
        selected=choose(pred,model["price"],questions)
        available=([0] if panel in fixed else [])+[1,2,3]
        utility=pred[:,:,0]-model["price"]*pred[:,:,1]
        short=np.array(available[:-1]);alternative=short[np.argmax(utility[:,short],axis=1)]
        gap=utility[:,3]-utility[np.arange(len(ids)),alternative]
        costs=[]
        for k in ids:
            by_seed=[]
            for s in map(str,SEEDS):
                vals=list(states[k][s])
                if panel in fixed:vals.insert(0,fixed[panel][s][k][1::2])
                by_seed.append(vals)
            costs.append(np.array(by_seed).transpose(1,0,2))
        local=lambda codes:np.array([available.index(code) for code in codes])
        reports[panel]=analyze(np.array(costs),local(selected),gap,local(alternative))
    atomic(out/"PURCHASE_AUDIT.json",dict(frozen=hash_file(out/"FROZEN.json"),reports=reports,
        scope="Exposed development replay. Actual Original70 gains are against the model's highest-scoring cheap alternative for the same question, before Original70's paid cost. Ranking uses the predicted gain minus the fitted cost price. Shared action per question in both seeds. 40,000 fixed-histogram random assignments per panel, conditional on per-seed generated and total token costs within 2.5% of the observed replay. Results include exact hindsight feasibility under half generated and nonincreasing total costs. No label-informed configuration is deployed."))
    print({k:(v["original_chosen"],v["bought_beneficial_both"],v["oracle_beneficial_both"],v["paid_gain_vs_preferred_short"]) for k,v in reports.items()})

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
