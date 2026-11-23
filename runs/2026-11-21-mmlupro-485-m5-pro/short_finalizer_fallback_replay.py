"""Bound and replay a serial base-model fallback after the compact finalizer."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from mmlupro_route_confirmation import SEEDS


POLICIES = ("none", "repair", "near_cap", "any_late_readout", "readout_margin_0.5",
            "readout_margin_1", "readout_margin_2", "readout_margin_4",
            "repair_or_uncertain", "repair_or_near_cap")


def triggers(trace):
    answer = trace.get("answer") or {}
    readout = trace.get("late_readout")
    repair = trace["route"] not in ("stop", "normalize", "verify")
    near_cap = answer.get("finish_reason") == "length" or len(answer.get("token_ids", ())) >= 360
    uncertain = bool(readout and readout["margin"] <= 1.)
    return {
        "none": False, "repair": repair, "near_cap": near_cap,
        "any_late_readout": bool(readout),
        **{f"readout_margin_{value:g}": bool(readout and readout["margin"] <= value)
           for value in (.5, 1., 2., 4.)},
        "repair_or_uncertain": repair or uncertain,
        "repair_or_near_cap": repair or near_cap,
    }


def measure(rows, rule):
    totals = defaultdict(lambda: dict(n=0, original_correct=0, hits=0, original_tokens=0,
                                      generation=0, selected_fallback=0))
    for row in rows:
        name = rule[row["fold"]] if isinstance(rule, dict) else rule
        choose = row["trigger"][name]
        a = totals[row["seed"]]
        a["n"] += 1
        a["original_correct"] += row["original_hit"]
        a["original_tokens"] += row["original_tokens"]
        a["hits"] += row["base_hit"] if choose else row["adapter_hit"]
        a["generation"] += row["adapter_tokens"] + (row["base_incremental"] if choose else 0)
        a["selected_fallback"] += choose
    for value in totals.values():
        value["delta_pp"] = 100 * (value["hits"]-value["original_correct"]) / value["n"]
        value["saving_pct"] = 100 * (1-value["generation"]/value["original_tokens"])
    return totals


def run(root):
    trial = root/"mmlupro-short-finalizer-adapter-development"/"paired_probe"
    reference = root/"mmlupro-477-route-confirmation"
    audit = json.loads((trial/"AUDIT.json").read_text())
    check = json.loads((reference/"AUDIT.json").read_text())
    rows = []
    for name, digest in audit["batches"].items():
        trace = trial/"batches"/name
        old = reference/"batches"/name
        assert sha256(trace.read_bytes()).hexdigest()==digest
        assert sha256(old.read_bytes()).hexdigest()==check["verified_batches"][name]
        sampled, control = json.loads(trace.read_text()), json.loads(old.read_text())
        assert (sampled["ids"],sampled["seed"])==(control["ids"],control["seed"])
        fold = int(sha256(("adapter-fallback-v1|"+name.split("-",1)[0]).encode()).hexdigest()[:8],16)%4
        for q,original,base,adapter in zip(sampled["ids"],control["arms"]["original70"]["rows"],
                                          sampled["arms"]["base_short"]["rows"],
                                          sampled["arms"]["adapter_short"]["rows"],strict=True):
            seed = sampled["seed"]
            assert all((a["problem_id"],a["seed"])==(q,seed) for a in (original,base,adapter))
            assert base["state"]["reasoning"]==adapter["state"]["reasoning"]
            assert base["state"]["prompt"]==adapter["state"]["prompt"]
            rows.append(dict(q=q,seed=seed,fold=fold,original_hit=original["correct"],
                             original_tokens=original["output_tokens"],base_hit=base["correct"],
                             base_incremental=base["output_tokens"]-len(base["state"]["reasoning"]),
                             adapter_hit=adapter["correct"],adapter_tokens=adapter["output_tokens"],
                             trigger=triggers(adapter)))
    assert len({(r["q"],r["seed"]) for r in rows})==len(rows)==256
    selected={}
    for fold in range(4):
        train=[row for row in rows if row["fold"]!=fold]
        choices=[]
        for index, policy in enumerate(POLICIES):
            stats=measure(train,policy)
            if min(s["saving_pct"] for s in stats.values())>=50:
                choices.append((min(s["delta_pp"] for s in stats.values()),-index,policy))
        selected[fold]=max(choices)[-1] if choices else "none"
    bound={}
    for seed in SEEDS:
        subset=[x for x in rows if x["seed"]==seed]
        base=sum(row["original_hit"] for row in subset)
        before=sum(row["adapter_hit"] for row in subset)
        need=max(0,base+1-before)
        repairs=sorted(row["base_incremental"] for row in subset if row["base_hit"]>row["adapter_hit"])
        tokens=sum(row["adapter_tokens"] for row in subset)+sum(repairs[:need])
        orig_tokens=sum(row["original_tokens"] for row in subset)
        bound[seed]=dict(extra_correct_required=need,beneficial_paid_branches=len(repairs),
                         oracle_saving_pct=100*(1-tokens/orig_tokens) if len(repairs)>=need else None)
    result = {
        "scope": "Observed-generation accounting on 128 exposed development questions. A triggered branch "
                 "pays both terminal stages with the shared native 64-token prefix charged once. The replay "
                 "uses full-group sampled outputs; route-dependent batch shapes and wall time require online validation.",
        "by_held_batch_fold": selected,
        "crossfit": measure(rows,selected),
        "oracle": bound,
        "descriptive": {p:measure(rows,p) for p in POLICIES},
    }
    file = trial/"FALLBACK_REPLAY.json"
    file.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("by_held_batch_fold","crossfit","oracle")},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
