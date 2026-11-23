"""Fit a nonlinear early-exit rule using only the observed draft."""

from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist

from mathbench_route_development import fit_ridge
from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
import portable_voc


NAME = "mmlupro-early-stop-kernel-development"


def kernel_factory(shrinkage,linear_cost):
    x_bound = None

    @lru_cache(maxsize=None)
    def folded_train(indices):
        observed = x_bound[list(indices)]
        center = observed.mean(axis=0)
        width = np.maximum(observed.std(axis=0),1e-7)
        visible = np.clip((observed-center)/width,-6,6)
        distances = cdist(visible,visible,"sqeuclidean")
        diameter = max(1.,float(np.median(distances[np.triu_indices(len(visible),1)]))) if len(visible)>1 else 1.
        gram = np.exp(-distances/diameter)
        gram[np.diag_indices(len(visible))] += shrinkage
        return center,width,visible,diameter,cho_factor(gram,check_finite=False)

    def configure(_):
        def predict(x,seen,test,delta,penalty):
            nonlocal x_bound
            if x_bound is None:
                x_bound = x
            assert x_bound is x
            assert not np.intersect1d(seen,test).size
            center,width,train,diameter,factor = folded_train(tuple(seen))
            held = np.clip((x[test]-center)/width,-6,6)
            score = np.exp(-cdist(held,train,"sqeuclidean")/diameter)
            mean = delta.mean(axis=0)
            estimate = score@cho_solve(factor,delta-mean,check_finite=False)+mean
            if linear_cost:
                estimate[:,1] = fit_ridge(x[seen],x[test],delta[:,1:2],penalty)[:,0]
            return estimate
        return predict

    return configure


def run(root):
    categories,loaded = load(root)
    layouts = {320:rebase_checkpoint(root,loaded,len(categories)),384:loaded}
    summaries,sources = {},{}
    for cap,data in layouts.items():
        acts,panels = incorporate(root,data)
        labels = (*acts[:EARLY],f"readout_{cap}",*acts[EARLY+1:])
        panels["485"] = complete_transfer(root,panels["485"])
        for panel in panels.values():
            sources.update(panel.sources)
        _,batch = contextualize(panels)
        summaries[cap] = {}
        for study,scope in (("477",{"477":batch["477"]}),("joint",batch)):
            summaries[cap][study] = {}
            for tag,params in (("linear",None),("kernel_gain",(.8,True)),("kernel_gain_and_cost",(.8,False))):
                model = kernel_factory(*params) if params is not None else None
                summaries[cap][study][tag] = fit_route(scope,512,labels,late_predictor=continuation_risks,
                    early_predictor=model)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=summaries,sources=sources,runner=portable_voc.hash_file(Path(__file__)),
        scope="Exposed development only. A Gaussian kernel predicts paired early versus later "
        "accuracy and optional generation cost. Standardization, kernel bandwidth, and "
        "action settings are training-fold only. The observed features and physically matched "
        "action ledgers are unchanged, including the 320-token continuation. "
        "No new generation, input or independent inference. No adaptive timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cap,cohorts in summaries.items():
        for name,variants in cohorts.items():
            for mode,r in variants.items():
                print(cap,name,mode,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3),v["passes"]) for s,v in r["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
