"""Check whether a batch-level early exit can avoid the cost of paying for cap 512."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap320_raw_readout import input_batches
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_mid_resume_routing import NAME as MID, append_mid
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW,load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES,add_categories,separate_risks
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_mixed_action_headroom import ACTIONS,data_477,data_485
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-batch-budget-envelope-development"
THRESHOLDS = (0,.25,.375,.5,.625,.75,.875,1,1.01)


def held_477(root):
    receipt = read(root/RAW/"ACQUISITION.json")
    sources,_,keys,initial,values,_ = load_raw_panel(root,receipt)
    early,late,ledger,allowed,ref,folds,seeds = values
    # The raw 512 draft supplies the continuation features; recovered drafts supply restart features.
    capped,_ = add_categories(late,keys,REG.with_name("cohort477.jsonl"))
    uncapped,_ = add_categories(early,keys,REG.with_name("cohort477.jsonl"))
    labels,ledger,allowed = append_mid(root,keys,initial,ledger,allowed)
    for i,label in enumerate(labels[1:],1):
        if int(label.rsplit("_",1)[-1])>320:
            allowed[:,i] = False
    trace = {}
    result = evaluate(early,capped,ledger,allowed,ref,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(uncapped,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=(*labels,*INDEPENDENT),continuation_labels=labels,replay_trace=trace)
    audit = root/MID/"AUDIT.json"
    assert json.loads(json.dumps(result))==read(audit)["results"]["up_to_320"]["result"]
    sources[str(audit.relative_to(root))] = portable_voc.hash_file(audit)
    return sources,dict(zip(keys,ledger[np.arange(len(keys)),trace["combined"]],strict=True))


def choices(root,study,late_predictions):
    load = data_477 if study=="477" else data_485
    sources,keys,ledger,_,original,seeds = load(root)
    _,_,_,lower_batches = controls(root,study)
    _,_,_,batch_rows = controls(root,study)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    index = {key:i for i,key in enumerate(keys)}
    pressure = np.full(len(keys),np.nan)
    floor = np.zeros(len(keys),dtype=int)
    seen = set()
    for (name,ids,seed,_,long,baseline),(pname,pids,pseed,first,*_) in zip(
            lower_batches,input_batches(root,study,batch_rows,tokenizer),strict=True):
        assert (name,ids,seed)==(pname,pids,pseed)
        ratio = sum((r["answer"] or {}).get("finish_reason")=="length" for r in first)/len(first)
        for qid,row,incumbent in zip(ids,long["rows"],baseline["rows"],strict=True):
            key = qid,seed
            assert key not in seen and key==(row["id"],row["seed"])==(incumbent["problem_id"],incumbent["seed"])
            seen.add(key)
            i = index[key]
            assert original[i,1]==incumbent["output_tokens"]
            pressure[i] = ratio
            floor[i] = len(row["state"]["reasoning"])+len((row["answer"] or {}).get("token_ids",[]))
    assert np.isfinite(pressure).all() and seen==set(keys)
    early = ledger[:,ACTIONS.index("readout_384")]
    late = np.asarray([late_predictions[key] for key in keys]) if late_predictions else None
    reports = {}
    for threshold in THRESHOLDS:
        stop = pressure>=threshold
        absolute = np.where(stop,early[:,1],floor)
        picks = np.where(stop[:,None],early,late) if late is not None else None
        results = {}
        for seed in np.unique(seeds):
            members = seeds==seed
            old_hit,old_gen,old_total = map(int,original[members].sum(axis=0))
            n = int(members.sum())
            paid = int(absolute[members].sum())
            data = dict(n=n,stop_at_384=int((stop&members).sum()),min_generated=paid,
                original70_generated=old_gen,upper_generation_saving_pct=100*(1-paid/old_gen),
                minimum_budget_pass=2*paid<=old_gen)
            if picks is not None:
                hit,gen,sub = map(int,picks[members].sum(axis=0))
                data.update(correct=hit,original_correct=old_hit,generated=gen,submitted=sub,
                    generated_saving_pct=100*(1-gen/old_gen),total_saving_pct=100*(1-(gen+sub)/old_total),
                    passes=(hit-old_hit)*1000>=n and 2*gen<=old_gen)
            results[int(seed)] = data
        reports[threshold] = results
    return sources,reports


def run(root):
    sources,held = held_477(root)
    panels = {}
    for study,prediction in (("477",held),("485",None)):
        stamps,panels[study] = choices(root,study,prediction)
        sources.update(stamps)
    for name in ("477","485"):
        manifest = root/f"mmlupro-cap320-raw-readout-{name}-development"/"AUDIT.json"
        sources[str(manifest.relative_to(root))] = portable_voc.hash_file(manifest)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(panels=panels,sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Exploratory development budget envelope for a fixed batch switch. The switch uses only "
        "the fraction of raw drafts reaching token 320. A dense batch stops and reads at 384. "
        "A sparse batch uses the 512 policy. Its observed 477 costs are paired held outcomes. "
        "Its 485 costs are lower bounds that charge the physically recorded 512 draft but assume no "
        "recovery, readout or continuation. No accuracy is imputed on 485. A budget lower bound "
        "that fails is conclusive for the recorded branches, while passing the bound is insufficient."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for threshold in THRESHOLDS:
        print(threshold, "477 held", [(s,r["correct"],round(r["generated_saving_pct"],2),r["passes"])
            for s,r in panels["477"][threshold].items()],"485 ceiling",
            [(s,round(r["upper_generation_saving_pct"],2),r["stop_at_384"])
            for s,r in panels["485"][threshold].items()])


if __name__=="__main__":
    run(Path(sys.argv[1]))
