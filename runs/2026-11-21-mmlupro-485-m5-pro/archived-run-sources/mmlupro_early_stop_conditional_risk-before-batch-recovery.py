"""Fit early accuracy gains and losses against genuinely held later decisions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import LONG_SLOTS,incorporate
from mmlupro_cap512_continuation import account
from mmlupro_cap512_mid_resume_routing import audit_attempt
from mmlupro_cap512_mid_transfer_485 import NAME as MID_485
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_retry_risk import separate_risks
from mmlupro_cap512_transfer_panel import NAME as TRANSFER
from mmlupro_initial_cap_checkpoint import checked_batch,controls,reconcile
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-early-stop-conditional-risk-development"


def complete_transfer(root,panel):
    directory = root/MID_485
    audit_path = directory/"AUDIT.json"
    audit,manifest = read(audit_path),read(directory/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["capped"],manifest["physical"],manifest["errors"])==(
        "complete",970,406,218,0)
    assert audit["registration"]==manifest["registration"] and len(audit["batches"])==122
    sources,questions,_,batches = controls(root,"485")
    assert manifest["registration"]["sources"]==sources
    standard = read(root/TRANSFER/"ACQUISITION.json")
    assert standard["batches"].keys()==audit["batches"].keys()
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(tokenizer_path)==manifest["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    index = {key:i for i,key in enumerate(panel.keys)}
    updated,allowed = panel.ledger.copy(),panel.eligible.copy()
    seen,opened = set(),set()
    for name,ids,seed,_,base,_ in batches:
        captured = checked_batch(directory/"batches"/name,audit["batches"][name])
        assert (captured["ids"],captured["seed"],captured["anchor"])==(ids,seed,standard["batches"][name])
        for qid,row,attempt,cost in zip(ids,base["rows"],captured["rows"],reconcile(base,tokenizer),strict=True):
            key = qid,seed
            assert key not in seen and key==(row["id"],row["seed"])
            seen.add(key)
            i = index[key]
            assert tuple(updated[i,0])==cost and (attempt is not None)==bool(allowed[i,1])
            if attempt is None:
                continue
            audit_attempt(attempt,questions[qid],tokenizer)
            updated[i,LONG_SLOTS] = account(row,attempt,cost[2])
            allowed[i,LONG_SLOTS] = True
            opened.add(key)
    assert seen==set(panel.keys) and len(opened)==406
    return replace(panel,ledger=updated,eligible=allowed,sources={**panel.sources,
        str(audit_path.relative_to(root)):portable_voc.hash_file(audit_path)})


def early_risks(incumbent):
    return separate_risks(incumbent,True)


def run(root,incomplete):
    categories,baseline = load(root)
    checkpoints = {320:rebase_checkpoint(root,baseline,len(categories)),384:baseline}
    results,sources = {},{}
    for cap,raw in checkpoints.items():
        names,panels = incorporate(root,raw)
        names = (*names[:EARLY],f"readout_{cap}",*names[EARLY+1:])
        if not incomplete:
            panels["485"] = complete_transfer(root,panels["485"])
        for panel in panels.values():
            sources.update(panel.sources)
        _,context = contextualize(panels)
        cases = {}
        for label,predictors in {
            "ridge_both":{},
            "conditional_early":{"early_predictor":early_risks},
            "conditional_late":{"late_predictor":continuation_risks},
            "conditional_both":{"early_predictor":early_risks,"late_predictor":continuation_risks},
        }.items():
            cases[label] = {cohort:fit_route(scope,512,names,**predictors)
                for cohort,scope in (("477",{"477":context["477"]}),("joint",context))}
        if incomplete:
            prior = read(root/f"mmlupro-cap{cap}-mid-continuation-development"/"AUDIT.json")
            for cohort,report in cases["ridge_both"].items():
                expected = prior["results"][cohort]["with_batch_pressure_ridge"]
                if cap==320:
                    report["fixed_readout_320"] = report.pop("fixed_readout_384")
                assert json.loads(json.dumps(report))==expected
        results[cap] = cases
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    path = folder/("WITHOUT_485_MID.json" if incomplete else "AUDIT.json")
    staged = path.with_suffix(".next")
    staged.write_text(json.dumps(dict(states={k:len(p.keys) for k,p in baseline.items()},sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        evaluator=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),
        transfer_485_has_extra320=not incomplete,results=results,
        scope="Nested grouped development replay. Early conditional risk uses the action selected "
        "by the subsequent, cross-fitted decision in the training folds as the incumbent. At "
        "the held early checkpoint it only sees the draft and the real batch truncation fraction. "
        "Late choices use the 512 draft. Measured costs include readouts and repeats. No independent "
        "inference or end-to-end timing."),indent=2)+"\n")
    staged.replace(path)
    for cap,cases in results.items():
        for method,reports in cases.items():
            for cohort,report in reports.items():
                print(cap,method,cohort,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3),v["passes"]) for s,v in report["by_seed"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--without-485-mid",action="store_true")
    args = parser.parse_args()
    run(args.root,args.without_485_mid)
