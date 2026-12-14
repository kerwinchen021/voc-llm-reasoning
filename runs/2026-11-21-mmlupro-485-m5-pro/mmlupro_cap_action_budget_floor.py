"""Find the least generated tokens attainable by measured development actions at the accuracy floor."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap384_raw_readout import NAME as RAW384, check_receipt, request_budget
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_raw_readout import NAME as RAW512, load_raw_panel
from mmlupro_initial_cap_checkpoint import checkpoint, checked_batch, controls, reconcile
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap-action-budget-floor-development"


def minimum_at_accuracy(records, allowed, minimum_correct, metric="generated"):
    """Pick the cheapest response, then purchase the cheapest one-correct-answer gains."""
    assert metric in ("generated","total")
    hits,generated,submitted = records.transpose(2,0,1)
    costs = generated if metric=="generated" else generated+submitted
    selected = np.empty(len(records),dtype=int)
    upgrades = []
    for i,(is_correct,row_cost,inputs,legal) in enumerate(zip(hits,costs,submitted,allowed,strict=True)):
        actions = np.flatnonzero(legal).tolist()
        ranked = sorted(actions,key=lambda a:(row_cost[a],-is_correct[a],inputs[a],a))
        selected[i] = ranked[0]
        if is_correct[ranked[0]]:
            continue
        if any(is_correct[a] for a in ranked):
            next_correct = next(a for a in ranked if is_correct[a])
            upgrades.append((int(row_cost[next_correct]-row_cost[ranked[0]]),
                             int(inputs[next_correct]-inputs[ranked[0]]),i,next_correct))
    rows = np.arange(len(records))
    current_correct = int(hits[rows,selected].sum())
    required = max(0,minimum_correct-current_correct)
    maximum_correct = current_correct+len(upgrades)
    if len(upgrades)<required:
        return None,maximum_correct
    for _,_,i,action in sorted(upgrades)[:required]:
        selected[i] = action
    assert allowed[rows,selected].all() and hits[rows,selected].sum()>=minimum_correct
    return selected,maximum_correct


def outcomes_384(root, keys, baseline):
    study = "477"
    sources,questions,seeds,batches = controls(root,study)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    folder = root/f"{RAW384}-{study}-development"
    collected = folder/"AUDIT.json"
    proof = read(collected) if collected.exists() else None
    if proof:
        assert read(folder/"manifest.json")["status"]=="complete"
        assert proof["registration"]["sources"]==sources
        sources[str(collected.relative_to(root))] = portable_voc.hash_file(collected)
    menu = ("end_with_384_recovery","readout_384","guarded_readout_384") if proof else ("end_with_384_recovery",)
    outcomes = np.repeat(baseline[:,None],len(menu),axis=1)
    enabled = np.zeros(outcomes.shape[:2],dtype=bool)
    index = {key:i for i,key in enumerate(keys)}
    seen = set()
    for name,ids,seed,short,long,_ in batches:
        short_cost,long_cost = (reconcile(arm,tokenizer) for arm in (short,long))
        new = None
        if proof:
            new = checked_batch(folder/"batches"/name,proof["batches"][name])
            anchor = sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
            assert (new["ids"],new["seed"],new["source"])==(ids,seed,anchor)
        readouts = new["rows"] if new else [None]*len(ids)
        for q,a,b,low,high,r in zip(ids,short["rows"],long["rows"],short_cost,long_cost,readouts,strict=True):
            key = (q,seed)
            assert key not in seen and key==(a["id"],a["seed"])==(b["id"],b["seed"])
            seen.add(key)
            i = index[key]
            assert np.array_equal(baseline[i],high)
            eligible = checkpoint(a,b)
            outcomes[i,0] = low
            enabled[i,0] = eligible
            if proof:
                assert (r is not None)==eligible
            if r is None:
                continue
            check_receipt(r,request_budget(a,questions[q],tokenizer),questions[q])
            direct = (r["correct"],r["base_out"]+r["generated"],r["base_in"]+r["submitted"])
            fallback = (low[0],low[1]+r["generated"],low[2]+r["submitted"])
            outcomes[i,1:] = (direct,direct if r["margin"]>=READOUT_MARGIN else fallback)
            enabled[i,1:] = True
    assert seen==set(keys)
    return sources,menu,outcomes,enabled


def compare(records,legal,labels,original,seeds):
    result = {}
    for seed in sorted(set(seeds)):
        group = seeds==seed
        outcomes = records[group]
        eligible = legal[group]
        baseline_correct,baseline_generated,baseline_total = original[group].sum(axis=0)
        needed = int(baseline_correct)+(int(group.sum())+999)//1000
        evidence = {"required_correct":needed,"original70_correct":int(baseline_correct)}
        for metric in ("generated","total"):
            chosen,maximum = minimum_at_accuracy(outcomes,eligible,needed,metric)
            if chosen is None:
                evidence[metric] = dict(feasible=False,max_correct=maximum)
                continue
            hits,generated,submitted = outcomes[np.arange(len(chosen)),chosen].sum(axis=0)
            evidence[metric] = dict(feasible=True,max_correct=maximum,correct=int(hits),
                generated=int(generated),submitted=int(submitted),
                generated_saving_pct=100*(1-generated/baseline_generated),
                total_saving_pct=100*(1-(generated+submitted)/baseline_total),
                generated_budget_remaining=int(baseline_generated//2-generated),
                actions={labels[i]:int(n) for i,n in sorted(Counter(chosen).items())})
        result[int(seed)] = evidence
    return result


def run(root):
    original_path = root/RAW512/"ACQUISITION.json"
    sources,batches,keys,labels,values,_ = load_raw_panel(root,read(original_path))
    _,_,ledger,allowed,original,_,seeds = values
    checkpoint_sources,menu,extra,extra_legal = outcomes_384(root,keys,ledger[:,0])
    sources.update(checkpoint_sources)
    base = (*labels,*INDEPENDENT)
    results = {
        "fixed_cap_controls":compare(np.column_stack((ledger[:,:1],extra[:,:1])),
            np.column_stack((allowed[:,:1],extra_legal[:,:1])),(base[0],menu[0]),original,seeds),
        "existing_512_menu":compare(ledger,allowed,base,original,seeds),
        "with_384_recovery":compare(np.column_stack((ledger,extra[:,:1])),
            np.column_stack((allowed,extra_legal[:,:1])),(*base,menu[0]),original,seeds),
    }
    if len(menu)>1:
        results["with_measured_384_readouts"] = compare(np.column_stack((ledger,extra)),
            np.column_stack((allowed,extra_legal)),(*base,*menu),original,seeds)
    for seed,row in results["existing_512_menu"].items():
        for metric in ("generated","total"):
            before,after = row[metric],results["with_384_recovery"][seed][metric]
            if before["feasible"]:
                def value(arm):
                    return arm["generated"] if metric=="generated" else arm["generated"]+arm["submitted"]
                assert after["feasible"] and value(after)<=value(before)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    destination = folder/("WITH_MEASURED_384.json" if len(menu)>1 else "AUDIT.json")
    pending = destination.with_suffix(".next")
    pending.write_text(json.dumps(dict(states=len(keys),physical_batches=batches,sources=sources,results=results,
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Exact per-seed hindsight minima under the Original70 +0.10 percentage-point accuracy floor. "
        "Scores and costs are from exposed development receipts. Labels at both checkpoints are visible to "
        "the optimizer. The minimum-generated and minimum-total solutions can differ. They do not represent "
        "a deployable policy, independently verified accuracy, or measured adaptive elapsed time."),indent=2)+"\n")
    pending.replace(destination)
    print(json.dumps({name:{seed:row["generated"] for seed,row in data.items()}
                      for name,data in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
