"""Defer the choice of later continuation until the 512-token draft is observed."""

from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_measured_routing import acquire_table
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_mixed_action_headroom import ACTIONS
from mmlupro_mixed_short_route import EARLY, fit_route
from mmlupro_mixed_training_data import load
import portable_voc


NAME = "mmlupro-cap320-deferred-routing-development"


def rebase_checkpoint(root, panels, category_count):
    result = {}
    for cohort,p in panels.items():
        stamps,raw,_,folds,features,_,_,capped = acquire_table(root,cohort,p.keys)
        assert np.array_equal(folds,p.folds)
        assert np.array_equal(raw[~capped],p.ledger[~capped,0])
        assert np.all(~p.eligible[:,EARLY] | capped)
        ledger,eligible = p.ledger.copy(),p.eligible.copy()
        ledger[:,EARLY] = raw
        eligible[:,EARLY] = capped
        early = np.c_[features,p.early[:,-category_count:]]
        result[cohort] = replace(p,early=early,ledger=ledger,eligible=eligible,sources={**p.sources,**stamps})
    return result


def run(root, late_conditional=False):
    categories,raw = load(root)
    panels = rebase_checkpoint(root,raw,len(categories))
    pressure_stats,with_pressure = contextualize(panels)
    names = list(ACTIONS)
    names[EARLY] = "readout_320"
    results = {}
    for tag,group in (("477",{"477":panels["477"]}),("joint",panels)):
        pressure_group = {k:with_pressure[k] for k in group}
        results[tag] = {}
        for cap in (224,512):
            cases = (
                ("raw_checkpoint",group,(None,)),
                ("with_batch_pressure",pressure_group,(None,)),
                ("with_batch_pressure_and_quota",pressure_group,(None,1,2,3)),
            )
            data = {}
            for case,features,quotas in cases:
                report = fit_route(features,cap,tuple(names),quotas=quotas,
                                   late_predictor=continuation_risks if late_conditional else None)
                report["fixed_readout_320"] = report.pop("fixed_readout_384")
                data[case] = report
            results[tag][cap] = data
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    output = folder/("CONDITIONAL_LATE.json" if late_conditional else "AUDIT.json")
    staged = output.with_suffix(".next")
    staged.write_text(json.dumps(dict(states={k:len(v.keys) for k,v in panels.items()},
        sources={p:d for panel in panels.values() for p,d in panel.sources.items()}, pressure=pressure_stats,
        runner=portable_voc.hash_file(Path(__file__)),
        route_runner=portable_voc.hash_file(Path(fit_route.__code__.co_filename)), results=results,
        late_conditional=late_conditional,
        late_runner=portable_voc.hash_file(Path(continuation_risks.__code__.co_filename)) if late_conditional else None,
        scope="Nested grouped development replay. The first decision uses only the raw 320 prefix "
        "and can pay for the numerical readout or continue the same decode. After continuing, the "
        "limit and readout choices use the newly observed 512 draft. Later training decisions used "
        "by the early learner are cross-fitted. Original70 and the component costs are matched by "
        "question and seed. No model inference, independent validation or adaptive timing."),indent=2)+"\n")
    staged.replace(output)
    for scope,caps in results.items():
        for cap,modes in caps.items():
            for mode,result in modes.items():
                print(scope,cap,mode,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3)) for s,v in result["by_seed"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--late-conditional",action="store_true")
    args = parser.parse_args()
    run(args.root,args.late_conditional)
