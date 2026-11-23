"""Cross-fit a prompt-only initial cap rule against the qualifying late 320 continuation."""

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import fit_ridge
from mathbench_transfer_fit import features
from mmlupro_cap320_measured_routing import acquire_table
from mmlupro_cap512_frozen_gate import fit_gate, select
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_mid_resume_routing import NAME as MID, append_mid
from mmlupro_cap512_pooled_freeze import fit_pooled_gate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_action_headroom import ACTIONS,data_477,data_485
from mmlupro_route_confirmation import REG,SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-prompt-shared-exit-development"
PRICES = (0.,.00005,.000125,.00025,.0005,.001,.002,.004)
LABELS = ("late_512","stop_384","stop_320")


def prompt_features(questions, ids, categories):
    return np.asarray([np.r_[features(questions[qid]),
        [questions[qid]["category"]==label for label in categories]] for qid in ids])


def group_keys(keys, seed_values):
    index = {key:i for i,key in enumerate(keys)}
    questions = sorted({qid for qid,_ in keys})
    groups = np.asarray([[index[qid,seed] for seed in seed_values] for qid in questions])
    assert groups.size==len(keys)
    return questions,groups


def late_controls(root,keys):
    receipt = root/RAW/"ACQUISITION.json"
    proof,batches,roster,labels,values,_ = load_raw_panel(root,read(receipt))
    assert keys==roster and batches==120
    recovered,raw,ledger,allowed,baseline,folds,_ = values
    labels,ledger,allowed = append_mid(root,keys,labels,ledger,allowed)
    labels_all = (*labels,*INDEPENDENT)
    for col,label in enumerate(labels[1:],1):
        if int(label.rsplit("_",1)[-1])>320:
            allowed[:,col] = False
    data = REG.with_name("cohort477.jsonl")
    capped,categories = add_categories(raw,keys,data)
    uncapped,_ = add_categories(recovered,keys,data)
    audit = root/MID/"AUDIT.json"
    reference = read(audit)["results"]["up_to_320"]["result"]
    proof[str(audit.relative_to(root))] = portable_voc.hash_file(audit)
    return proof,labels,labels_all,ledger,allowed,baseline,folds,capped,uncapped,categories,reference


def controller(labels,names,ledger,allowed,baseline,folds,seeds,capped,uncapped):
    """Fit the late gate with precisely the folds allowed to supply labels."""
    @lru_cache(maxsize=None)
    def gate(groups):
        train = np.flatnonzero(np.isin(folds,groups))
        assert len(groups)>=3 and len(train)>0
        calibrate = {}
        costs,legal = ledger[train],allowed[train]
        evaluate(uncapped[train],capped[train],costs,legal,baseline[train],folds[train],seeds[train],None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(costs,labels),
            restart_panel=(uncapped[train],costs,legal),restart_predictor=separate_risks(costs[:,0,0],True),
            restart_penalties=PENALTIES,actions=names,continuation_labels=labels,full_calibration=calibrate)
        index = np.arange(len(train))
        return (fit_pooled_gate(capped[train],costs,legal,index,labels,calibrate["continuation"]),
            fit_gate(uncapped[train],costs,legal,index,names,range(len(labels),len(names)),calibrate["restart"]))

    def outcomes(groups, test):
        assert not np.isin(folds[test],groups).any()
        continuing,finish = gate(groups)
        chosen = []
        for i in test:
            model,visible = (continuing,capped[i]) if allowed[i,1] else (finish,uncapped[i])
            legal = frozenset(label for label,ok in zip(names,allowed[i],strict=True) if ok)
            winner = select(model,visible,legal)
            chosen.append(names.index(winner))
        return ledger[test,chosen]

    return outcomes


def accuracy_and_cost(outcomes, baseline, seed_values, actions):
    summary = {}
    for i,seed in enumerate(seed_values):
        n = len(outcomes)
        hit,gen,sub = map(int,outcomes[:,i].sum(axis=0))
        old,old_gen,old_total = map(int,baseline[:,i].sum(axis=0))
        summary[seed] = dict(n=n,correct=hit,original_correct=old,generated=gen,submitted=sub,
            accuracy_delta_pp=100*(hit-old)/n,generated_saving_pct=100*(1-gen/old_gen),
            total_saving_pct=100*(1-(gen+sub)/old_total),passes=(hit-old)*1000>=n and 2*gen<=old_gen)
    return dict(by_seed=summary,shared_question_actions=dict(zip(LABELS,
        np.bincount(actions,minlength=len(LABELS)).tolist(),strict=True)))


def choose(expected,price,rule):
    average_cost = expected[:,:,:,1].mean(axis=2)
    gain = expected[:,:,:,0]
    paired = gain.mean(axis=2) if rule=="mean" else gain.min(axis=2)
    return np.c_[np.zeros(len(expected)),paired-price*average_cost].argmax(axis=1)


def stress_485(root, x477,targets,categories):
    sources,keys,ledger,_,original,seeds = data_485(root)
    proof,early320,*_ = acquire_table(root,"485",keys)
    sources.update(proof)
    _,records,seed_values,batches = controls(root,"485")
    qids,groups = group_keys(keys,seed_values)
    floor = {}
    for _,ids,seed,_,long,_ in batches:
        for qid,row in zip(ids,long["rows"],strict=True):
            assert (qid,seed)==(row["id"],row["seed"])
            floor[qid,seed] = len(row["state"]["reasoning"])+len((row["answer"] or {}).get("token_ids",[]))
    assert floor.keys()==set(keys)
    x = prompt_features(records,qids,categories)
    expected = fit_ridge(x477,x,targets.reshape(len(targets),-1),80.).reshape(len(qids),2,len(seed_values),2)
    costs = np.stack((np.asarray([floor[k] for k in keys]),ledger[:,ACTIONS.index("readout_384"),1],
                      early320[:,1]),axis=1)
    reference = original[groups]
    limits = {}
    for rule in ("mean","worst"):
        cases = {}
        for price in PRICES:
            selected = choose(expected,price,rule)
            chosen = costs[groups,selected[:,None]]
            cases[str(price)] = {s:dict(n=len(qids),
                optimistic_generated_saving_pct=float(100*(1-chosen[:,j].sum()/reference[:,j,1].sum())),
                lower_budget_pass=bool(2*chosen[:,j].sum()<=reference[:,j,1].sum()))
                for j,s in enumerate(seed_values)}
        limits[rule] = cases
    return sources,limits


def run(root):
    source,keys,base,_,original,seeds = data_477(root)
    proof,labels,names,ledger,legal,reference,folds,capped,uncapped,categories,prior = late_controls(root,keys)
    source.update(proof)
    assert np.array_equal(reference,original)
    _,bank,_,_ = controls(root,"477")
    proof,stop320,*_ = acquire_table(root,"477",keys)
    source.update(proof)
    stop384 = base[:,ACTIONS.index("readout_384")]
    ids,groups = group_keys(keys,SEEDS)
    assert np.all(folds[groups]==folds[groups[:,[0]]])
    x = prompt_features(bank,ids,categories)
    outer = tuple(map(int,np.unique(folds)))
    pair_folds = folds[groups[:,0]]
    late = controller(labels,names,ledger,legal,reference,folds,seeds,capped,uncapped)
    alternatives = np.stack((stop384[groups],stop320[groups]),axis=1)
    estimates = np.zeros((len(ids),2,len(SEEDS),2))
    late_held = np.zeros((len(ids),len(SEEDS),3),dtype=int)
    for fold in outer:
        train = tuple(g for g in outer if g!=fold)
        train_questions = np.flatnonzero(pair_folds!=fold)
        test_questions = np.flatnonzero(pair_folds==fold)
        earlier = np.zeros_like(late_held)
        for inner in train:
            sample = np.flatnonzero(pair_folds==inner)
            earlier[sample] = late(tuple(g for g in train if g!=inner),groups[sample].ravel()).reshape(-1,len(SEEDS),3)
        target = alternatives[train_questions,:,:,:2]-earlier[train_questions,None,:,:2]
        estimates[test_questions] = fit_ridge(x[train_questions],x[test_questions],
            target.reshape(len(train_questions),-1),80.).reshape(-1,2,len(SEEDS),2)
        late_held[test_questions] = late(train,groups[test_questions].ravel()).reshape(-1,len(SEEDS),3)
    control = accuracy_and_cost(late_held,original[groups],SEEDS,np.zeros(len(ids),dtype=int))
    for seed,row in control["by_seed"].items():
        assert all(row[key]==prior["residual_correction"][str(seed)][key] for key in ("correct","generated","submitted"))
    combined = np.concatenate((late_held[:,None],alternatives),axis=1)
    variants = {}
    for rule in ("mean","worst"):
        cases = {}
        for price in PRICES:
            which = choose(estimates,price,rule)
            cases[str(price)] = accuracy_and_cost(combined[np.arange(len(ids)),which],original[groups],SEEDS,which)
        variants[rule] = cases
    joint_targets = alternatives[:,:,:,:2]-late_held[:,None,:,:2]
    receipts,stress = stress_485(root,x,joint_targets,categories)
    source.update(receipts)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(sources=source,runner=portable_voc.hash_file(Path(__file__)),
        questions_477=len(ids),late_control=control,results_477=variants,optimistic_transfer_485=stress,
        scope="Exposed development data. Before generation, choose the same cap for both seeds of "
        "a question using only its prompt and known category. The training comparison to the capped "
        "late policy is nested; the late policy that supplies an early training label has seen "
        "neither the question nor that early model's held fold. Every pre-specified price is shown "
        "separately. Transfer to 485 uses all 477 training labels and charges only the paid draft "
        "when selecting 512, as a lower bound; no 485 accuracy is inferred at that cap."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for rule,cases in variants.items():
        for price,result in cases.items():
            print(rule,price,{s:(v["correct"],round(v["generated_saving_pct"],3),v["passes"])
                for s,v in result["by_seed"].items()},
                "485 ceiling",{s:round(v["optimistic_generated_saving_pct"],3) for s,v in stress[rule][price].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
