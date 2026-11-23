"""Test the 384-token early decision with the measured 320-token continuation."""

import json
from pathlib import Path
import sys

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
import portable_voc


NAME = "mmlupro-cap384-mid-continuation-development"


def run(root):
    _,original = load(root)
    names,panels = incorporate(root,original)
    renamed = list(names)
    renamed[EARLY] = "readout_384"
    names = tuple(renamed)
    pressure,expanded = contextualize(panels)
    results = {}
    for cohort,scope in (("477",{"477":panels["477"]}),("joint",panels)):
        alternatives = {"raw":scope,"with_batch_pressure":{name:expanded[name] for name in scope}}
        results[cohort] = {}
        for features,data in alternatives.items():
            for estimator,predictor in (("ridge",None),("conditional",continuation_risks)):
                for quotas in ((None,),(None,1,2,3)):
                    label = f"{features}_{estimator}" + ("_with_limit" if len(quotas)>1 else "")
                    # The three actual continuation lengths in the reused long slots now end at 320.
                    results[cohort][label] = fit_route(data,512,names,quotas=quotas,late_predictor=predictor)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states={k:len(v.keys) for k,v in panels.items()},pressure=pressure,actions=names,
        sources={p:h for panel in panels.values() for p,h in panel.sources.items()},
        runner=portable_voc.hash_file(Path(__file__)),
        evaluator=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),results=results,
        scope="Grouped development replay with 384 as the initial decision. At 512, the newly measured "
        "320 continuation replaces the 512 continuation. The new action is unavailable on 485, where "
        "its receipts are absent. The 512 slot selector uses actual paid features. No independent "
        "inference or end-to-end timing is measured."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cohort,variants in results.items():
        for name,outcome in variants.items():
            print(cohort,name,{s:(r["correct"],round(r["generated_saving_pct"],3),r["passes"])
                              for s,r in outcome["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
