"""Apply the unchanged 477-trained continuation gate to the exposed, newer 485 receipts."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap512_continuation import LABELS, MODES
from mmlupro_cap512_frozen_gate import select
from mmlupro_cap512_long_quota import limit_batch
from mmlupro_cap512_long_resume import LIMIT
from mmlupro_cap512_pooled_freeze import RAW_NAME
from mmlupro_cap512_raw_readout import ACTIONS
from mmlupro_cap512_retry_risk import logistic_probability
from mmlupro_cap512_transfer_routing import ACQUISITION, record_controls, summarize_controls, training_rows
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-frozen-485-stress-development"
MENU = (*LABELS,*(f"long_{mode}_{LIMIT}" for mode in MODES),*ACTIONS)
LIMITED = np.array([label.startswith("long_") for label in MENU])


def utilities(gate, features):
    x = np.asarray(features,dtype=float)[None,:]
    assert x.shape==(1,gate["width"]) and np.isfinite(x).all()
    scores = np.full(len(MENU),-np.inf)
    scores[0] = 0.
    for label,model in gate["actions"].items():
        base,helps,harms = (logistic_probability(model[key],x)[0] for key in ("base","corrects","regresses"))
        cost = model["cost"]
        projected = (np.column_stack((np.ones(len(x)),(x-cost["center"])/cost["scale"])) @ cost["weight"])[0]
        scores[MENU.index(label)] = (1-base)*helps-base*harms-gate["settings"]["price"]*projected
    assert np.isfinite(scores[scores!=-np.inf]).all()
    assert MENU[int(scores.argmax())]==select(gate,features,gate["actions"])
    return scores


def replay_block(block, original, tokenizer, questions, categories, gate, controls):
    inputs = record_controls(controls,block,original,tokenizer)
    rows = block["base"]["rows"]
    reference = np.array([(r["correct"],r["output_tokens"],r["input_tokens_submitted"]) for r in original["rows"]])
    assert list(reference[:,1:].sum(axis=0))==[original["generated"],original["submitted"]]
    base = np.array([(row["correct"],row["output_tokens"],submitted)
                     for row,submitted in zip(rows,inputs,strict=True)])
    outcomes = np.repeat(base[:,None],len(MENU),axis=1)
    estimates = np.full(outcomes.shape[:2],-np.inf)
    estimates[:,0] = 0.
    eligible = [i for i,raw in enumerate(block["readouts"]) if raw is not None]
    for i,(features,cost) in zip(eligible,training_rows(block,inputs,tokenizer,questions,categories),strict=True):
        assert tuple(cost[0])==tuple(base[i])
        outcomes[i] = cost
        estimates[i] = utilities(gate,features)
    picks = {"fixed_512":np.zeros(len(rows),dtype=int),"frozen_477":estimates.argmax(axis=1),
             **{f"frozen_477_long_limit_{quota}":limit_batch(estimates,LIMITED,quota) for quota in (1,2)}}
    return reference,outcomes,picks


def report_seed(row, original, actions):
    n = original["states"]
    correct = row["correct"]-original["correct"]
    assert n==row["states"]==485 and correct==row["corrected"]-row["spoiled"]
    return dict(n=n,correct=row["correct"],original70_correct=original["correct"],
        accuracy_delta_pp=100*correct/n,generated=row["generated"],submitted=row["submitted"],
        generated_saving_pct=100*(1-row["generated"]/original["generated"]),
        total_saving_pct=100*(1-(row["generated"]+row["submitted"])/(original["generated"]+original["submitted"])),
        paired_corrected=row["corrected"],paired_spoiled=row["spoiled"],actions=actions,
        meets_joint_point_targets=1000*correct>=n and 2*row["generated"]<=original["generated"])


def run(root):
    folder = root/ACQUISITION
    proof,manifest = (read(folder/name) for name in ("ACQUISITION.json","manifest.json"))
    assert (manifest["status"],manifest["states"],manifest["errors"])==("complete",970,0)
    assert proof["registration"]==manifest["registration"] and len(proof["batches"])==122
    historical_path = root/"AUDIT_BY_SEED.json"
    assert portable_voc.hash_file(historical_path)==proof["registration"]["prior_exposure"]
    historical = read(historical_path)
    references = {Path(path).name:(path,digest) for path,digest in historical["batch_sha256"].items()}
    assert references.keys()==proof["batches"].keys()
    plan = portable_voc.verify_inputs(portable_voc.CROSS,proof["registration"]["cross_registration"])
    question_path = portable_voc.CROSS.with_name("cohort485.jsonl")
    questions = {row["id"]:row for row in map(json.loads,question_path.read_text().splitlines())}
    frozen = root/RAW_NAME
    weights_path = frozen/"FULL_DEV_WEIGHTS.json"
    frozen_audit = frozen/"AUDIT.json"
    assert read(frozen_audit)["products"][weights_path.name]==portable_voc.hash_file(weights_path)
    weights = read(weights_path)
    assert (weights["model"],weights["q"])==(portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    assert not weights["folds"]["0"]["restart"]["actions"]
    categories,gate = weights["categories"],weights["folds"]["0"]["continuation"]
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    total,control,counts = (defaultdict(Counter) for _ in range(3))
    seen = set()
    for name,new_digest in sorted(proof["batches"].items()):
        file = folder/"batches"/name
        previous,digest = references[name]
        assert portable_voc.hash_file(file)==new_digest and portable_voc.hash_file(root/previous)==digest
        block,old = read(file),read(root/previous)
        assert (block["ids"],block["seed"])==(old["ids"],old["seed"])
        seed = block["seed"]
        pairs = {(key,seed) for key in block["ids"]}
        assert len(pairs)==len(block["ids"]) and seen.isdisjoint(pairs)
        seen.update(pairs)
        reference,outcomes,picks = replay_block(block,old["arms"]["original70"],tokenizer,questions,categories,gate,control)
        hits,generated,submitted = map(int,reference.sum(axis=0))
        total[seed,"original70"].update(states=len(reference),correct=hits,generated=generated,submitted=submitted)
        for tag,chosen in picks.items():
            result = outcomes[np.arange(len(chosen)),chosen]
            hits,generated,submitted = map(int,result.sum(axis=0))
            changes = result[:,0]-reference[:,0]
            total[seed,tag].update(states=len(chosen),correct=hits,generated=generated,submitted=submitted,
                corrected=int((changes>0).sum()),spoiled=int((changes<0).sum()))
            counts[seed,tag].update(MENU[i] for i in chosen)
    assert seen=={(key,seed) for key in plan["ids"] for seed in plan["seeds"]}
    summarize_controls(control,historical["metrics_by_seed"])
    by_seed = {seed:{tag:report_seed(row,total[seed,"original70"],counts[seed,tag])
                     for (s,tag),row in total.items() if s==seed and tag!="original70"} for seed in plan["seeds"]}
    output = root/NAME
    output.mkdir(exist_ok=True)
    staged = output/"AUDIT.next"
    sources = {str(path.relative_to(root)):portable_voc.hash_file(path) for path in (
        folder/"ACQUISITION.json",weights_path,frozen_audit,historical_path)}
    staged.write_text(json.dumps(dict(states=len(seen),physical_batches=len(proof["batches"]),by_seed=by_seed,
        sources=sources,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Exposed 485-question replay. The 477-trained weights are unchanged. Only their original "
        "actions and alternatives with a fixed per-batch long-continuation limit are evaluated. "
        "Historical Original70 and candidate action costs are paired. No new adaptive elapsed time or "
        "independent evaluation."),indent=2)+"\n")
    staged.replace(output/"AUDIT.json")
    print(json.dumps(by_seed,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
