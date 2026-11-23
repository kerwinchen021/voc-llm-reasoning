"""Combine the paid 320-token early exit with the new intermediate continuation."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap512_mid_resume import NAME as MID
from mmlupro_cap512_mid_resume_routing import append_mid
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY, fit_route
from mmlupro_mixed_training_data import load
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap320-mid-continuation-development"
LONG_SLOTS = tuple(i for i,label in enumerate(ACTIONS) if label.startswith("long_"))


def incorporate(root, panels):
    archive = root/RAW/"ACQUISITION.json"
    _,_,keys,base_names,values,_ = load_raw_panel(root,read(archive))
    _,_,initial,legal,*_ = values
    names,records,eligible = append_mid(root,keys,base_names,initial,legal)
    new_names = names[len(base_names):]
    assert len(LONG_SLOTS)==len(new_names)==3
    expected = tuple(ACTIONS[i].removesuffix("_512")+"_320" for i in LONG_SLOTS)
    assert new_names==expected and all(label.endswith("_320") for label in new_names)
    columns = [names.index(name) for name in new_names]
    audit = root/MID/"AUDIT.json"
    stamp = {str(audit.relative_to(root)):portable_voc.hash_file(audit)}
    staged = {}
    for study,panel in panels.items():
        ledger,allowed = panel.ledger.copy(),panel.eligible.copy()
        if study=="477":
            assert panel.keys==keys
            ledger[:,LONG_SLOTS] = records[:,columns]
            allowed[:,LONG_SLOTS] = eligible[:,columns]
        else:
            allowed[:,LONG_SLOTS] = False
        staged[study] = replace(panel,ledger=ledger,eligible=allowed,sources={**panel.sources,**stamp})
    actions = list(ACTIONS)
    actions[EARLY] = "readout_320"
    for i,label in zip(LONG_SLOTS,new_names,strict=True):
        actions[i] = label
    return tuple(actions),staged


def run(root):
    categories,original = load(root)
    raw = rebase_checkpoint(root,original,len(categories))
    actions,panels = incorporate(root,raw)
    pressure,observed = contextualize(panels)
    results = {}
    for cohort,available in (("477",{"477":panels["477"]}),("joint",panels)):
        results[cohort] = {}
        for desc,feature in (("raw",available),("with_batch_pressure",{name:observed[name] for name in available})):
            for variant,predictor in (("ridge",None),("conditional",continuation_risks)):
                for quota in ((None,),(None,1,2,3)):
                    # The route's long-action slots are the three re-bound, measured 320 limits.
                    fitted = fit_route(feature,512,actions,quotas=quota,late_predictor=predictor)
                    fitted["fixed_readout_320"] = fitted.pop("fixed_readout_384")
                    tag = f"{desc}_{variant}" + ("_with_limit" if len(quota)>1 else "")
                    results[cohort][tag] = fitted
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states={k:len(p.keys) for k,p in panels.items()},pressure=pressure,actions=actions,
        sources={path:sha for p in panels.values() for path,sha in p.sources.items()},
        runner=portable_voc.hash_file(Path(__file__)),
        route_runner=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),results=results,
        scope="Development replay. The first checkpoint decides to read at 320 or continue the same "
        "decode to 512. At 512, measured added 320-token actions replace the prior added 512 limit. "
        "The new action is disabled on the 485 development panel, where its physical receipts are "
        "absent. Limits, regularization and costs are chosen within the training folds. "
        "No fresh inference or full adaptive timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cohort,variants in results.items():
        for name,report in variants.items():
            print(cohort,name,{s:(v["correct"],round(v["generated_saving_pct"],3),v["passes"])
                              for s,v in report["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
