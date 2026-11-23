"""Evaluate decisions after a paid numerical readout using paired development receipts."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_budget_frontier_live import NAME as FRONTIER
from mmlupro_cap512_continuation import CAPS, MODES, NAME as SHORT, READOUT_MARGIN
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_resume import LIMIT, NAME as LONG
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import ACTIONS as RAW_ACTIONS, NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_draft_action_audit import numeric_mention
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap512-postreadout-resume-development"
STOP = "retain_paid_readout"


def account_after_readout(stop, trial):
    """Resume the unchanged draft. If no new answer is adopted, retain the paid readout."""
    _,prior_generated,prior_submitted = stop
    generated = prior_generated+trial["generated"]
    submitted = prior_submitted+trial["submitted"]
    if trial["complete"]:
        return [(trial["correct"],generated,submitted)]*len(MODES)
    later = trial["readout"]
    generated_after = generated+later["generated"]
    submitted_after = submitted+later["submitted"]
    use_later = (later["correct"],generated_after,submitted_after)
    retain = (stop[0],generated_after,submitted_after)
    return [(stop[0],generated,submitted),use_later,use_later if later["margin"]>=READOUT_MARGIN else retain]


def readout_features(row, receipt):
    margin = receipt["margin"]
    assert np.isfinite(margin)
    chosen = float(numeric_value(receipt["value"]))
    text = row["answer"]["text"]
    support = [numeric_mention(segment,[chosen])[1] for segment in (text,text[-280:])]
    return (margin,*support)


def build_serial_panel(root,sources,captured,keys,labels,ledger,allowed):
    receipts = {}
    for tag,filename in ((FRONTIER,"AUDIT.json"),(SHORT,"AUDIT.json"),(LONG,"ACQUISITION.json")):
        asset = root/tag/filename
        receipts[tag] = read(asset)["batches"]
        sources[str(asset.relative_to(root))] = portable_voc.hash_file(asset)
        assert receipts[tag].keys()==captured["batches"].keys()
    receipts[RAW] = captured["batches"]
    size = len(labels)-len(RAW_ACTIONS)
    assert labels[size:]==RAW_ACTIONS
    actions = (STOP,*labels[1:size])
    keep = np.r_[np.arange(size),np.arange(len(labels),ledger.shape[1])]
    serial = ledger[:,keep]
    legal = allowed[:,keep]
    extra_features = np.zeros((len(keys),3))
    index = {key:i for i,key in enumerate(keys)}
    seen = set()
    diagnostics = defaultdict(lambda:defaultdict(Counter))
    direct = labels.index("raw_readout_0")
    assert np.array_equal(allowed[:,direct],allowed[:,1])
    for name,digest in sorted(receipts[FRONTIER].items()):
        batch = {}
        for tag,hashes in receipts.items():
            path = root/tag/"batches"/name
            assert portable_voc.hash_file(path)==hashes[name]
            batch[tag] = read(path)
        base,raw,short,long = (batch[tag] for tag in (FRONTIER,RAW,SHORT,LONG))
        ids,seed = base["ids"],base["seed"]
        assert all((r["ids"],r["seed"],r["source"])==(ids,seed,digest) for r in (raw,short,long))
        trials = [short["trials"][str(cap)] for cap in CAPS]+[long["rows"]]
        assert len(trials)==3 and len(actions)==1+len(trials)*len(MODES)
        for qid,row,receipt,*resumes in zip(ids,base["arms"]["512"]["rows"],raw["rows"],*trials,strict=True):
            key = (qid,seed)
            assert (row["id"],row["seed"])==key and key not in seen
            seen.add(key)
            i = index[key]
            assert (receipt is not None)==bool(allowed[i,direct])
            assert all((attempt is not None)==bool(allowed[i,direct]) for attempt in resumes)
            if receipt is None:
                continue
            stop = ledger[i,direct]
            serial[i,0] = stop
            options = [result for attempt in resumes for result in account_after_readout(stop,attempt)]
            serial[i,1:size] = options
            delta = serial[i,1:size,1:]-serial[i,0,1:]
            assert np.all(delta>0)
            extra_features[i] = readout_features(row,receipt)
            confidence = "margin_at_least_0_4" if receipt["margin"]>=READOUT_MARGIN else "margin_below_0_4"
            diagnostics[seed][confidence].update(states=1,stop_correct=int(stop[0]),
                can_correct=int(not stop[0] and serial[i,1:size,0].any()),
                can_spoil=int(bool(stop[0]) and not serial[i,1:size,0].all()))
    assert seen==set(keys) and sum(x["states"] for bins in diagnostics.values() for x in bins.values())==151
    return actions,serial,legal,extra_features,diagnostics


def run(root):
    begin = perf_counter()
    raw = root/RAW
    captured = read(raw/"ACQUISITION.json")
    sources,batches,keys,labels,panel,_ = load_raw_panel(root,captured)
    design,draft,ledger,allowed,original,folds,seeds = panel
    actions,serial,legal,observed,diagnostics = build_serial_panel(root,sources,captured,keys,labels,ledger,allowed)
    topic = REG.with_name("cohort477.jsonl")
    early,_ = add_categories(draft,keys,topic)
    late,_ = add_categories(design,keys,topic)
    restart = separate_risks(serial[:,0,0],True)
    shared = continuation_risks(serial,actions)
    references = raw/"AUDIT.json"
    sources[str(references.relative_to(root))] = portable_voc.hash_file(references)
    results = {"choose_before_readout":read(references)["result"]}
    for name,x,limit in (("serial_without_readout_features",early,50),
                         ("serial_with_readout_features",np.c_[early,observed],50),
                         ("serial_with_readout_features_margin",np.c_[early,observed],48)):
        results[name] = evaluate(design,x,serial,legal,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=shared,
            restart_panel=(late,serial,legal),restart_predictor=restart,restart_penalties=PENALTIES,
            actions=(*actions,*INDEPENDENT),continuation_labels=actions,planning_generation_pct=limit)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    pending = folder/"AUDIT.next"
    pending.write_text(json.dumps(dict(states=len(keys),physical_batches=batches,sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),seconds=perf_counter()-begin,
        readout_margin_diagnostic=diagnostics,results=results,
        scope="Exposed 477 questions only. Both seeds of a question stay grouped. Once a raw draft "
        "has stopped at 512, always pay for its readout. A chosen continuation uses the unchanged "
        "draft and charges every submitted and generated token. A failed box or rejected guarded "
        "readout retains the first answer. The new policy was replayed from physical action receipts; "
        "it has no new end-to-end measurement or independent evaluation."),indent=2)+"\n")
    pending.replace(folder/"AUDIT.json")
    print(json.dumps({name:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                           for seed,row in report["residual_correction"].items()}
                      for name,report in results.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
