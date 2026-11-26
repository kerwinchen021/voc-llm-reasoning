"""Test batch-level truncation pressure in a matched, nested development replay."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_mixed_short_route import EARLY, NAME as REFERENCE, fit_route
from mmlupro_mixed_training_data import load
import portable_voc


NAME = "mmlupro-batch-pressure-route-development"


def contextualize(panels):
    observations,expanded = {},{}
    for name,panel in panels.items():
        groups,inverse = np.unique(panel.batches,return_inverse=True)
        sizes = np.bincount(inverse)
        capped = np.bincount(inverse,weights=panel.eligible[:,EARLY]).astype(int)
        fraction = (capped/sizes)[inverse]
        expanded[name] = replace(panel,early=np.column_stack((panel.early,fraction)),
                                 late=np.column_stack((panel.late,fraction)))
        observations[name] = dict(batches=len(groups),capped_states=int(capped.sum()),
            batches_by_number_capped=dict(sorted(Counter(map(int,capped)).items())),
            dense_batches=int((capped/sizes>.25).sum()))
    return observations,expanded


def run(root, long_only):
    _,panels = load(root)
    previous = root/REFERENCE/"AUDIT.json"
    reference = json.loads(previous.read_text())["results"]
    observations,with_pressure = contextualize(panels)
    results = {}
    if long_only:
        for label,cutoff in (("unrestricted",None),("one_quarter",.25),("one_half",.50)):
            results[label] = fit_route(with_pressure,512,long_batch_ceiling=cutoff)
    else:
        for cap in (112,224):
            baseline = fit_route(panels,cap)
            assert json.loads(json.dumps(baseline))==reference[str(cap)]
            results[cap] = dict(baseline=baseline,
                observed_fraction=fit_route(with_pressure,cap),
                observed_fraction_with_limits=fit_route(with_pressure,cap,quotas=(None,1,2,3)))
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    output = folder/("RESTRICTED_LONG.json" if long_only else "AUDIT.json")
    staged = output.with_suffix(".next")
    sources = {**next(iter(panels.values())).sources,str(previous.relative_to(root)):portable_voc.hash_file(previous)}
    staged.write_text(json.dumps(dict(states=sum(len(p.keys) for p in panels.values()),sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),observed_pressure=observations,results=results,
        scope="Previously exposed 477 and 485 questions. Each batch and seed is kept together. At the "
        "384 checkpoint add the fraction of the original batch still generating. A dense batch has "
        "more than one-quarter capped. Optional quotas limit the number extending from 384 to 512 "
        "within a dense batch; inner folds choose no limit or one, two, or three. The restricted-long "
        "analysis allows an additional 512-token decode only below its stated capped fraction ceiling. All action outcomes "
        "and both token costs are from prior measured receipts. No new inference or adaptive timing, "
        "and no held-out source was opened."),indent=2)+"\n")
    staged.replace(output)
    if long_only:
        summary = {label:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                          for seed,row in result["by_seed"].items()} for label,result in results.items()}
    else:
        summary = {cap:{name:{s:[v["correct"],v["generated_saving_pct"],v["total_saving_pct"]]
                              for s,v in result["by_seed"].items()}
                       for name,result in block.items()} for cap,block in results.items()}
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]),"--restricted-long" in sys.argv[2:])
