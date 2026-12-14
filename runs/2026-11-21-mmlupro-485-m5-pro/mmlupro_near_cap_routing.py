"""Choose between the new initial checkpoints and the paid 512 continuation."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap384_raw_readout import check_receipt,request_budget
from mmlupro_cap512_joint_routing import decision_features
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer,early_risks
from mmlupro_initial_cap_checkpoint import checked_batch,controls,reconcile
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_near_cap_readout import CAPS,NAME as RAW,REQUESTS,prefix_rows
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-near-cap-routing-development"


def load_near(root,panel,study,cap,category_count):
    source,bank,seeds,batches = controls(root,study)
    folder = root/RAW
    proof,state = read(folder/"AUDIT.json"),read(folder/"manifest.json")
    assert (state["status"],state["states"],state["errors"])==("complete",1924,0)
    assert state["registration"]==proof["registration"] and len(proof["batches"])==242
    assert proof["registration"]["sources"][study]==source
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path)==proof["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    pane = {}
    for name,ids,seed,_,base,_ in batches:
        relative = f"{study}/{name}"
        batch = checked_batch(folder/relative,proof["batches"][relative])
        archive = sha256(json.dumps(base["rows"],sort_keys=True).encode()).hexdigest()
        assert (batch["ids"],batch["seed"],batch["source"])==(ids,seed,archive)
        early = prefix_rows(base["rows"],cap,tokenizer)
        for qid,row,value,fixed in zip(ids,early,batch["arms"][str(cap)]["rows"],reconcile(base,tokenizer),strict=True):
            key = qid,seed
            assert key not in pane and key==(row["id"],row["seed"])
            draft = row["answer"]
            eligible = (draft or {}).get("finish_reason")=="length"
            assert eligible==(value is not None)
            if eligible:
                check_receipt(value,request_budget(row,bank[qid],tokenizer),bank[qid])
                fixed = (value["correct"],value["base_out"]+value["generated"],value["base_in"]+value["submitted"])
            features,_ = decision_features(bank[qid],{"answer":draft},True)
            pane[key] = (fixed,features,eligible)
    assert pane.keys()==set(panel.keys)
    measured,features,eligible = map(np.asarray,zip(*(pane[key] for key in panel.keys),strict=True))
    cap_slot = CAPS.index(cap)
    for seed in seeds:
        mask = panel.seeds==seed
        assert (mask&eligible).sum()==REQUESTS[seed][cap_slot]
        summary = proof["by_seed"][str(seed)][f"direct_{cap}"]
        assert measured[mask].sum(axis=0).tolist()==[summary[k] for k in ("correct","generated","submitted")]
    assert np.array_equal(measured[~eligible],panel.ledger[~eligible,0])
    assert np.all(~panel.eligible[:,1] | eligible)
    outcomes,allowed = panel.ledger.copy(),panel.eligible.copy()
    outcomes[:,EARLY] = measured
    allowed[:,EARLY] = eligible
    source[str((folder/"AUDIT.json").relative_to(root))] = portable_voc.hash_file(folder/"AUDIT.json")
    return replace(panel,early=np.c_[features,panel.early[:,-category_count:]],ledger=outcomes,
        eligible=allowed,sources={**panel.sources,**source})


def run(root):
    categories,base = load(root)
    names,original = incorporate(root,base)
    original["485"] = complete_transfer(root,original["485"])
    results,sources,pressure = {},{},{}
    for cap in CAPS:
        arms = (*names[:EARLY],f"readout_{cap}",*names[EARLY+1:])
        panels = {study:load_near(root,panel,study,cap,len(categories)) for study,panel in original.items()}
        for panel in panels.values():
            sources.update(panel.sources)
        pressure[cap],augmented = contextualize(panels)
        cases = {}
        for tag,early in (("linear",None),("conditional",early_risks)):
            cases[tag] = {}
            for cohort,scope in (("477",{"477":augmented["477"]}),("joint",augmented)):
                cases[tag][cohort] = fit_route(scope,512,arms,late_predictor=continuation_risks,early_predictor=early)
                cases[tag][cohort]["fixed_early_readout"] = cases[tag][cohort].pop("fixed_readout_384")
        results[cap] = cases
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=results,pressure=pressure,sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),route=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),
        scope="Exposed development. 432 and 448 use physical numerical readout and exact recorded "
        "prefixes. At the first checkpoint choose only using that visible prefix and the measured "
        "batch truncation fraction. If continued, the later gate may use the 512 draft and measured "
        "extra-320 actions. The remaining budget, value and late training actions are nested by "
        "question and physical batch. No adaptive timing or independent inference."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cap,variants in results.items():
        for tag,by_cohort in variants.items():
            for name,report in by_cohort.items():
                print(cap,tag,name,{seed:(r["correct"],round(r["generated_saving_pct"],3),
                    round(r["total_saving_pct"],3),r["passes"]) for seed,r in report["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
