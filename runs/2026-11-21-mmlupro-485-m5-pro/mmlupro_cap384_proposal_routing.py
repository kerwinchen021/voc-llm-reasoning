"""Evaluate routing to proposal verification on held development folds."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap384_proposal_verification import ARMS, NAME as VERIFICATION
from mmlupro_cap384_raw_readout import NAME as RAW384
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_mixed_short_route import ACTIONS, EARLY, extend_with_blind, fit_route
from mmlupro_mixed_training_data import load
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import grade_answer


def add_verification(root, panels):
    folder = root/VERIFICATION
    proof = read(folder/"AUDIT.json")
    state = read(folder/"manifest.json")
    assert (state["status"],state["attempts"],state["states"],state["errors"])==("complete",273,954,0)
    assert proof["registration"]==state["registration"] and len(proof["batches"])==120
    paid_folder = root/f"{RAW384}-477-development"
    paid_hashes = read(paid_folder/"AUDIT.json")["batches"]
    assert proof["registration"]["paid_readout"]==portable_voc.hash_file(paid_folder/"AUDIT.json")
    assert paid_hashes.keys()==proof["batches"].keys()
    roster = REG.with_name("cohort477.jsonl")
    questions = {r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
    expanded = {}
    for cohort,panel in panels.items():
        extra = np.repeat(panel.ledger[:,EARLY,None],len(ARMS),axis=1)
        eligible = np.zeros(extra.shape[:2],dtype=bool)
        if cohort=="477":
            index = {key:i for i,key in enumerate(panel.keys)}
            seen,totals = set(),{int(s):Counter() for s in set(panel.seeds)}
            for name,digest in proof["batches"].items():
                batch = checked_batch(folder/"batches"/name,digest)
                paid = checked_batch(paid_folder/"batches"/name,paid_hashes[name])
                seed = batch["seed"]
                assert (paid["ids"],paid["seed"],paid_hashes[name])==(batch["ids"],seed,batch["paid"])
                for qid,row,prior in zip(batch["ids"],batch["rows"],paid["rows"],strict=True):
                    key = (qid,seed)
                    i = index[key]
                    assert key not in seen and (row is not None)==(prior is not None)==bool(panel.eligible[i,EARLY])
                    seen.add(key)
                    if row is None:
                        continue
                    base = panel.ledger[i,EARLY]
                    assert prior["value"]==row["proposal"] and prior["correct"]==base[0]
                    gen,sub = len(row["draw"]["token_ids"]),row["submitted"]
                    readout = row.get("readout")
                    value = row["boxed"]
                    if readout is not None:
                        assert value is None
                        value = readout["value"]
                        gen += readout["generated"]
                        sub += readout["submitted"]
                    problem = questions[qid]
                    hit = int(grade_answer(r"\boxed{"+value+"}",problem["answer"],problem["grader"]).correct)
                    guarded = hit if readout is None or readout["margin"]>=READOUT_MARGIN else base[0]
                    for j,(arm,correct) in enumerate(zip(ARMS,(hit,guarded),strict=True)):
                        extra[i,j] = (correct,base[1]+gen,base[2]+sub)
                        totals[seed].update({arm+"_corrected":int(correct>base[0]),arm+"_spoiled":int(correct<base[0]),
                                             arm+"_gen":gen,arm+"_submitted":sub})
                    eligible[i] = True
                    totals[seed].update(issued=1,boxed=int(row["boxed"] is not None))
            assert seen==set(panel.keys) and eligible[:,0].sum()==273
            assert {str(seed):counts for seed,counts in totals.items()}==proof["by_seed"]
        sources = {**panel.sources,str((folder/"AUDIT.json").relative_to(root)):
                   portable_voc.hash_file(folder/"AUDIT.json")}
        expanded[cohort] = replace(panel,ledger=np.column_stack((panel.ledger,extra)),
                                   eligible=np.column_stack((panel.eligible,eligible)),sources=sources)
    return expanded


def run(root):
    _,panels = load(root)
    _,panels = contextualize(panels)
    blind,blind_names = extend_with_blind(root,panels)
    proposed = add_verification(root,panels)
    both = add_verification(root,blind)
    baseline = root/"mmlupro-batch-pressure-route-development"/"AUDIT.json"
    configs = (("base",panels,ACTIONS,()),("proposal",proposed,(*ACTIONS,*ARMS),ARMS),
               ("blind",blind,blind_names,()),("both",both,(*blind_names,*ARMS),ARMS))
    results = {tag:fit_route(data,224,names,quotas=(None,1,2,3),extra_early=added)
               for tag,data,names,added in configs}
    assert json.loads(json.dumps(results["base"]))==read(baseline)["results"]["224"]["observed_fraction_with_limits"]
    sources = dict(next(iter(both.values())).sources)
    sources[str(baseline.relative_to(root))] = portable_voc.hash_file(baseline)
    directory = root/VERIFICATION
    staged = directory/"ROUTING.next"
    staged.write_text(json.dumps(dict(states=sum(len(p.keys) for p in panels.values()),sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        route_runner=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),
        results=results,scope="Nested replay on exposed 485 and 477 questions. Verification can only be "
        "selected where it was measured on 477. Fold predictions use raw features at the checkpoint "
        "before the optional paid readout. Same-question seeds and full batches stay in one fold. "
        "Includes real input and generated token charges of selected actions. No independent inference "
        "or end-to-end adaptive timing."),indent=2)+"\n")
    staged.replace(directory/"ROUTING.json")
    print(json.dumps({tag:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"],
        sum(row["counts"].get(arm,0) for arm in ARMS)] for seed,row in report["by_seed"].items()}
        for tag,report in results.items()},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
