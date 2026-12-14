"""Test whether frozen Original70 scores improve a later early-exit decision."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_deferred_routing import rebase_checkpoint
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer,early_risks
from mmlupro_frozen_q_routing import q_features
from mmlupro_initial_cap_checkpoint import checkpoint,controls
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_route_confirmation import REG
import portable_voc
from stochastic_voc.adapter import FrozenQAdapter
from voc_controller.state import State


NAME = "mmlupro-early-stop-frozen-q-development"


def compute(root,study,panel,q):
    sources,questions,_,batches = controls(root,study)
    states,details = {},Counter()
    clock = perf_counter()
    for _,ids,seed,short,long,_ in batches:
        for qid,row,later in zip(ids,short["rows"],long["rows"],strict=True):
            key = qid,seed
            assert key not in states and key==(row["id"],row["seed"])==(later["id"],later["seed"])
            assert row["state"] is not None
            checkpoint(row,later)
            native = State.from_dict(row["state"])
            assert native.problem_id==qid and native.prefix_seed==seed and native.question==questions[qid]["question"]
            assert len(native.reasoning)<=64
            v = q_features(q,native)
            assert v.shape==(20,) and np.isfinite(v).all()
            states[key] = v
            details.update(scored=1,nonzero=int(np.count_nonzero(v)>0))
    assert states.keys()==set(panel.keys)
    return np.vstack([states[key] for key in panel.keys]),dict(**details,cpu_seconds=perf_counter()-clock),sources


def run(root):
    reg = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,reg)
    cross = portable_voc.verify_inputs(portable_voc.CROSS,portable_voc.hash_file(portable_voc.CROSS))
    assert plan["original"]==cross["original"] and plan["original"]["sha256"]==portable_voc.Q_SHA
    model = FrozenQAdapter(portable_voc.source_path(plan["original"]["path"]),expected_sha256=portable_voc.Q_SHA)
    categories,initial = load(root)
    raw_features,scored,sources = {},{},{}
    for study,panel in initial.items():
        raw_features[study],scored[study],new = compute(root,study,panel,model)
        sources.update(new)
    layouts = {320:rebase_checkpoint(root,initial,len(categories)),384:initial}
    results = {}
    for cap,base in layouts.items():
        actions,paired = incorporate(root,base)
        names = (*actions[:EARLY],f"readout_{cap}",*actions[EARLY+1:])
        paired["485"] = complete_transfer(root,paired["485"])
        variants = {label:{} for label in ("baseline","q_at_early_exit","q_at_later_choice","q_at_both")}
        for study,panel in paired.items():
            native = raw_features[study]
            early = np.c_[panel.early,native]
            late = np.c_[panel.late,native]
            variants["baseline"][study] = panel
            variants["q_at_early_exit"][study] = replace(panel,early=early)
            variants["q_at_later_choice"][study] = replace(panel,late=late)
            variants["q_at_both"][study] = replace(panel,early=early,late=late)
            sources.update(panel.sources)
        results[cap] = {}
        for var,panels in variants.items():
            _,with_context = contextualize(panels)
            results[cap][var] = {tag:fit_route(scope,512,names,late_predictor=continuation_risks,early_predictor=early_risks)
                for tag,scope in (("477",{"477":with_context["477"]}),("joint",with_context))}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=results,states={k:len(p.keys) for k,p in initial.items()},
        q_sha256=model.sha256,scored=scored,sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),q_features=portable_voc.hash_file(Path(q_features.__code__.co_filename)),
        scope="Exposed development only. Frozen Original70 features use the real paid native "
        "prefix, original feasibility mask, five-head means and paired uncertainties. They do "
        "not alter the downstream action menu or charge additional generation or input. Both "
        "seeds and whole physical batches stay in one held fold; no independent inference "
        "or end-to-end adaptive timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for cap,variants in results.items():
        for var,scopes in variants.items():
            for dev,report in scopes.items():
                print(cap,var,dev,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3),v["passes"]) for s,v in report["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
