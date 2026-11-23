"""Reconcile where the paired 384/512 controls spend their measured token budgets."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_initial_cap_checkpoint import controls
from mmlupro_v60_submitted_audit import recover
import portable_voc


NAME = "mmlupro-initial-cap-485-cost-development"
RECOVERY = ("bounded_restart","repair","restart","fallback")


def cost_parts(row, tokenizer):
    initial = {key:row[key] for key in ("state","answer")}
    input_base = recover(initial,tokenizer)
    ledger = row["ledger"]
    result = {"initial":(ledger["prefix"]+ledger["answer"],input_base)}
    for stage in RECOVERY:
        result[stage] = (ledger[stage],recover({**initial,stage:row[stage]},tokenizer)-input_base)
    last = row.get("late_readout") or {}
    result["numeric_readout"] = (ledger.get("readout_selected_output_charge",0),last.get("submitted",0))
    assert result["numeric_readout"][0]==last.get("selected_output_charge",0)
    generated,submitted = np.array(list(result.values())).sum(axis=0)
    assert generated==row["output_tokens"] and submitted==recover(row,tokenizer)
    return result


def account_arm(arm, tokenizer, stages):
    hit=generated=submitted=0
    for row in arm["rows"]:
        parts = cost_parts(row,tokenizer)
        hit += int(row["correct"])
        generated += row["output_tokens"]
        submitted += sum(paid for _,paid in parts.values())
        for name,(output,paid) in parts.items():
            stages[name].update(generated=output,submitted=paid,
                                states_with_cost=int(bool(output or paid)))
    assert (generated,submitted)==(arm["generated"],arm["submitted"])
    return (len(arm["rows"]),hit,generated,generated+submitted,arm["seconds"])


def intervals(blocks, seed):
    a = np.asarray(blocks)
    assert np.all(a[:,0,0]==a[:,1,0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(a),size=(20_000,len(a)))
    n = a[:,0,0][indices].sum(axis=1)
    differences = a[:,1,1:]-a[:,0,1:]
    points = differences.sum(axis=0)/a[:,0,0].sum()
    bootstrap = differences[indices].sum(axis=1)/n[:,None]
    points[0] *= 100
    bootstrap[:,0] *= 100
    names = ("accuracy_delta_pp","generated_delta_per_question","total_delta_per_question","seconds_delta_per_question")
    return {metric:dict(delta=float(points[i]),paired_batch_ci95=np.quantile(bootstrap[:,i],[.025,.975]).tolist())
            for i,metric in enumerate(names)}


def run(root):
    sources,questions,seeds,batches = controls(root,"485")
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    stats = defaultdict(lambda:defaultdict(Counter))
    paired = defaultdict(list)
    seen = set()
    for _,ids,seed,short,long,_ in batches:
        keys = {(qid,seed) for qid in ids}
        assert seen.isdisjoint(keys) and len(keys)==len(ids)
        seen.update(keys)
        for arm in (short,long):
            assert [(row["id"],row["seed"]) for row in arm["rows"]]==[(qid,seed) for qid in ids]
        values = [account_arm(arm,tokenizer,stats[seed,cap]) for cap,arm in ((384,short),(512,long))]
        paired[seed].append(values)
    assert seen=={(qid,seed) for qid in questions for seed in seeds}
    report = {}
    for seed in seeds:
        assert len(paired[seed])==61
        components = {}
        for name,short in stats[seed,384].items():
            longer = stats[seed,512][name]
            components[name] = dict(fixed_384=short,fixed_512=longer,delta_512_vs_384={
                key:longer[key]-short[key] for key in ("generated","submitted","states_with_cost")})
        report[seed] = dict(components=components,paired_512_minus_384=intervals(paired[seed],seed))
    output = root/NAME
    output.mkdir(exist_ok=True)
    staged = output/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(seen),physical_batches=sum(map(len,paired.values())),
        sources=sources,runner_sha256=portable_voc.hash_file(Path(__file__)),by_seed=report,
        scope="Exposed development data. Generated and submitted costs reconcile to every physical "
        "batch. Paired intervals resample the batch within one seed. Both fixed arms share questions "
        "and seeds; 384 runs before 512. The elapsed difference is descriptive under that ordering."),indent=2)+"\n")
    staged.replace(output/"AUDIT.json")
    print(json.dumps({seed:row["paired_512_minus_384"] for seed,row in report.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
