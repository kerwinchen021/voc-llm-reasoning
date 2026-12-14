"""Measure the remaining headroom under identical early-action choices for both seeds."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csr_matrix,kron

from mmlupro_cap320_measured_routing import acquire_table
from mmlupro_cap512_batch_budget_envelope import held_477
from mmlupro_mixed_action_headroom import ACTIONS,data_477
import portable_voc


NAME = "mmlupro-cap512-early-exit-oracle-development"


def minimize(records,reference,seeds,labels):
    questions,n_arms,n_seeds,fields = records.shape
    assert (n_seeds,fields)==(len(seeds),3)
    fixed = records[:,0].sum(axis=0)
    old = reference.sum(axis=0)
    minimum_correct = old[:,0]+(questions+999)//1000
    budget = old[:,1]//2
    assert np.all(fixed[:,0]>=minimum_correct) and np.all(fixed[:,1]<=budget)
    variables = questions*n_arms
    choose_one = kron(csr_matrix(np.eye(questions)),csr_matrix(np.ones((1,n_arms))),format="csr")
    constraints = [
        LinearConstraint(choose_one,np.ones(questions),np.ones(questions)),
        LinearConstraint(records[:,:,:,0].reshape(variables,n_seeds).T,minimum_correct,np.inf),
        LinearConstraint(records[:,:,:,1].reshape(variables,n_seeds).T,-np.inf,budget),
    ]
    solution = milp(records[:,:,:,1].sum(axis=2).ravel(),integrality=np.ones(variables),
                    bounds=Bounds(0,1),constraints=constraints,options={"time_limit":45.,"mip_rel_gap":0.})
    assert solution.success,solution.message
    choices = solution.x.reshape(questions,n_arms).argmax(axis=1)
    protected = records[np.arange(questions),choices].sum(axis=0)
    assert np.all(protected[:,0]>=minimum_correct) and np.all(protected[:,1]<=budget)
    summary = {}
    for j,seed in enumerate(seeds):
        old_hit,old_gen,old_total = map(int,old[j])
        hit,generated,submitted = map(int,protected[j])
        summary[seed] = dict(correct=hit,original_correct=old_hit,
            generated_saving_pct=100*(1-generated/old_gen),generated=generated,
            total_saving_pct=100*(1-(generated+submitted)/old_total),submitted=submitted,
            extra_headroom_relative_to_late_policy=int(fixed[j,1]-generated))
    return dict(by_seed=summary,chosen_for_both_seeds={labels[i]:n for i,n in Counter(map(int,choices)).items()})


def run(root):
    sources,keys,ledger,_,original,seeds = data_477(root)
    proof,late = held_477(root)
    sources.update(proof)
    proof,early320,*_ = acquire_table(root,"477",keys)
    sources.update(proof)
    stop384 = ledger[:,ACTIONS.index("readout_384")]
    late512 = np.asarray([late[key] for key in keys])
    questions = sorted({qid for qid,_ in keys})
    seed_values = tuple(map(int,np.unique(seeds)))
    fingerprints = {key:i for i,key in enumerate(keys)}
    groups = np.asarray([[fingerprints[qid,s] for s in seed_values] for qid in questions])
    assert len(questions)==477 and groups.size==len(keys)
    reference = original[groups]
    tables = {}
    for name,menu in (("384_only",(("late_512",late512),("stop_384",stop384))),
                      ("320_and_384",(("late_512",late512),("stop_384",stop384),("stop_320",early320)))):
        names,sequence = zip(*menu,strict=True)
        records = np.stack([control[groups] for control in sequence],axis=1)
        tables[name] = minimize(records,reference,seed_values,names)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(questions=len(questions),sources=sources,results=tables,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Hindsight on exposed 477 states only. For every question, use the same cap choice in "
        "both seeds, starting from the exact held late policy. Minimize generation subject to each "
        "seed meeting the existing accuracy and budget thresholds. Outcomes, which a real selector "
        "does not observe before choosing, are required here. No new inference or policy fitting."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps(tables,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
