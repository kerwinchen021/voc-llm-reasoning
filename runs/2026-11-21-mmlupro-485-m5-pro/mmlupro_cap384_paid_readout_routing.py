"""Test item-level early stopping after paying for the observed 384-token readout."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap384_raw_readout import NAME as RAW, check_receipt, request_budget
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_postreadout_resume import readout_features
from mmlupro_draft_action_audit import numeric_mention
from mmlupro_initial_cap_checkpoint import checked_batch, checkpoint, controls
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY, fit_route
from mmlupro_mixed_training_data import load
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap384-paid-readout-routing-development"
EARLY_FALLBACK = ACTIONS.index("end_with_384_recovery")


def observations(root, study, panel):
    _,questions,_,batches = controls(root,study)
    folder = root/f"{RAW}-{study}-development"
    audit_file = folder/"AUDIT.json"
    audit = read(audit_file)
    state = read(folder/"manifest.json")
    assert state["registration"]==audit["registration"]
    assert state["status"]=="complete" and not state["errors"] and state["states"]==len(panel.keys)
    tokenizer_file = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(tokenizer_file)==audit["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    index = {key:i for i,key in enumerate(panel.keys)}
    early,late = np.zeros((len(index),3)),np.zeros((len(index),2))
    surcharge = np.zeros((len(index),2),dtype=int)
    seen = set()
    for name,ids,seed,short,long,_ in batches:
        measured = checked_batch(folder/"batches"/name,audit["batches"][name])
        anchor = sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
        assert (measured["ids"],measured["seed"],measured["source"])==(ids,seed,anchor)
        for qid,a,b,receipt in zip(ids,short["rows"],long["rows"],measured["rows"],strict=True):
            key = qid,seed
            assert key==(a["id"],a["seed"])==(b["id"],b["seed"]) and key not in seen
            seen.add(key)
            i = index[key]
            assert (receipt is not None)==checkpoint(a,b)==bool(panel.eligible[i,EARLY])
            if receipt is None:
                continue
            check_receipt(receipt,request_budget(a,questions[qid],tokenizer),questions[qid])
            surcharge[i] = receipt["generated"],receipt["submitted"]
            expected = receipt["correct"],receipt["base_out"]+surcharge[i,0],receipt["base_in"]+surcharge[i,1]
            assert tuple(panel.ledger[i,EARLY])==expected
            early[i] = readout_features(a,receipt)
            numeric = float(numeric_value(receipt["value"]))
            tokens = b["answer"]["token_ids"]
            tail = tokenizer.decode(tokens[len(a["answer"]["token_ids"]):],skip_special_tokens=True)
            late[i] = [numeric_mention(segment,[numeric])[1] for segment in (tail,tail[-280:])]
    assert seen==set(panel.keys) and int((surcharge[:,0]>0).sum())==state["readouts"]
    return early,late,surcharge,{str(audit_file.relative_to(root)):portable_voc.hash_file(audit_file)}


def paid_panels(root, panels):
    with_cost,with_early,with_both = {},{},{}
    for study,panel in panels.items():
        confidence,agreement,cost,proof = observations(root,study,panel)
        records = panel.ledger.copy()
        records[:,:EARLY_FALLBACK,1:] += cost[:,None,:]
        assert np.array_equal(records[:,EARLY],panel.ledger[:,EARLY])
        updated = replace(panel,ledger=records,sources={**panel.sources,**proof})
        added = replace(updated,early=np.c_[panel.early,confidence])
        with_cost[study] = updated
        with_early[study] = added
        with_both[study] = replace(added,late=np.c_[panel.late,confidence,agreement])
    return with_cost,with_early,with_both


def run(root):
    _,original = load(root)
    actions,panels = incorporate(root,original)
    names = (*actions[:EARLY],"readout_384",*actions[EARLY+1:])
    cost,early,both = paid_panels(root,panels)
    variants = {"unpaid_baseline":panels,"paid_signal_hidden":cost,"paid_early_signal":early,
                "paid_early_and_late_signal":both}
    results = {}
    for name,variant in variants.items():
        _,with_pressure = contextualize(variant)
        cases = {}
        for cohort,scope in (("477",{"477":with_pressure["477"]}),("joint",with_pressure)):
            cases[cohort] = {}
            for label,predictor in (("ridge",None),("conditional",continuation_risks)):
                # The existing long slots contain the three physically measured extra-320 actions.
                cases[cohort][label] = fit_route(scope,512,names,late_predictor=predictor)
        results[name] = cases
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states={k:len(v.keys) for k,v in panels.items()},
        sources={p:h for panel in both.values() for p,h in panel.sources.items()},
        runner=portable_voc.hash_file(Path(__file__)),
        evaluator=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),results=results,
        scope="Whole-question and batch grouped development replay. At 384, paid variants see only "
        "the actual numerical readout, its margin and evidence in the observed draft. Continued "
        "paths keep that full charge, and the late feature variant adds agreement in the later "
        "draft, without using a 512 readout before paying for that action. Extra-320 actions at "
        "512 remain unavailable on 485, where their physical receipts are missing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for variant,cohorts in results.items():
        for cohort,estimators in cohorts.items():
            for estimator,summary in estimators.items():
                print(variant,cohort,estimator,{s:(r["correct"],round(r["generated_saving_pct"],3),
                    round(r["total_saving_pct"],3),r["passes"]) for s,r in summary["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
