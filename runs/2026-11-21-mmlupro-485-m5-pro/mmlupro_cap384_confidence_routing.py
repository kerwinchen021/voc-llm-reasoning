"""Evaluate whether token-level confidence improves capped-draft stopping."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap384_raw_readout import request_budget
from mmlupro_cap384_token_confidence import EXPECTED,NAME as CAPTURE
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer,early_risks
from mmlupro_initial_cap_checkpoint import checked_batch,checkpoint,controls
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_short_confidence import positions
from mmlupro_short_confidence_audit import confidence_features,correctness_quality
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-confidence-routing-development"


def observe(root,study,panel):
    folder = root/CAPTURE
    asset = folder/"AUDIT.json"
    summary,status = read(asset),read(folder/"manifest.json")
    assert (status["status"],status["states"],status["readouts"],status["errors"])==("complete",1924,800,0)
    assert summary["registration"]==status["registration"] and len(summary["batches"])==242
    source,bank,seeds,batches = controls(root,study)
    assert source==summary["registration"]["sources"][study]
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(token_path)==summary["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(token_path))
    lookup = {k:i for i,k in enumerate(panel.keys)}
    signals,recorded = np.zeros((len(lookup),40)),np.zeros(len(lookup),dtype=int)
    visits = set()
    for name,ids,seed,short,long,_ in batches:
        relative = f"{study}/{name}"
        asset_batch = checked_batch(folder/relative,summary["batches"][relative])
        assert (asset_batch["ids"],asset_batch["seed"])==(ids,seed)
        capped = [(i,row) for i,(row,later) in enumerate(zip(short["rows"],long["rows"],strict=True))
                  if checkpoint(row,later)]
        measured = asset_batch["rows"]
        assert set(measured)=={str(i) for i,_ in capped}
        exact = {i:request_budget(row,bank[row["id"]],tokenizer)[0]-len(row["state"]["prompt"])+383
                 for i,row in capped}
        width = max(exact.values(),default=0)
        for i,qid in enumerate(ids):
            key = qid,seed
            assert key not in visits
            visits.add(key)
            target = lookup[key]
            assert (i in exact)==panel.eligible[target,EARLY]
            if i not in exact:
                continue
            values = measured[str(i)]
            assert (values["local_positions"],values["padded"],values["submitted"],values["generated"])==(
                positions(384),width,exact[i],384)
            signals[target] = confidence_features(values)
            recorded[target] = width
    assert visits==set(lookup) and (len(visits),int((recorded>0).sum()))==EXPECTED[study]
    assert np.isfinite(signals).all()
    for seed in seeds:
        assert recorded[panel.seeds==seed].sum()==summary["by_seed"][str(seed)]["actual_submitted"]
    return signals,recorded,{str(asset.relative_to(root)):portable_voc.hash_file(asset)}


def run(root):
    _,initial = load(root)
    names,base = incorporate(root,initial)
    names = (*names[:EARLY],"readout_384",*names[EARLY+1:])
    base["485"] = complete_transfer(root,base["485"])
    signal,charge,proof = {},{},{}
    for study,panel in base.items():
        signal[study],charge[study],sources = observe(root,study,panel)
        proof.update(sources)
    models,diagnostics = {},{}
    for tag in ("no_observation","observation_charged","confidence"):
        features = {}
        for study,panel in base.items():
            if tag=="no_observation":
                features[study] = panel
                continue
            data = panel.ledger.copy()
            data[:,:,2] += charge[study][:,None]
            x = panel.early if tag=="observation_charged" else np.c_[panel.early,signal[study]]
            features[study] = replace(panel,early=x,ledger=data)
            if tag=="confidence":
                raw = panel.ledger[:,EARLY,0]
                eligible = panel.eligible[:,EARLY]
                diagnostics[study] = {k:correctness_quality(xx,panel.folds,eligible,raw)
                    for k,xx in (("raw_draft",panel.early),("with_confidence",x))}
        _,context = contextualize(features)
        models[tag] = {group:{method:fit_route(scope,512,names,late_predictor=continuation_risks,
            early_predictor=predictor) for method,predictor in (("linear",None),("conditional",early_risks))}
            for group,scope in (("477",{"477":context["477"]}),("joint",context))}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=models,early_readout_correctness=diagnostics,
        sources={**{name:h for panel in base.values() for name,h in panel.sources.items()},**proof},
        runner=portable_voc.hash_file(Path(__file__)),
        scope="Exposed development replay. The scored tokens are all in the paid initial draft. "
        "Charge the separately measured padded input on every affected policy path, including "
        "those that continue. No tokens are imputed to a cache. Early signal labels and late "
        "interventions use grouped nested folds. No independent evaluation or adaptive timing."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for tag,cohorts in models.items():
        for cohort,variants in cohorts.items():
            for label,outcome in variants.items():
                print(tag,cohort,label,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3),v["passes"]) for s,v in outcome["by_seed"].items()})
    print("Early readout correctness",diagnostics)


if __name__=="__main__":
    run(Path(sys.argv[1]))
