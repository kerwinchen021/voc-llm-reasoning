"""Test whether paid 384-draft representations improve the early-exit decision."""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

from mmlupro_batch_pressure_route import contextualize
from mmlupro_cap320_mid_continuation_route import incorporate
from mmlupro_cap384_latent_capture import NAME as CAPTURE,EXPECTED
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_early_stop_conditional_risk import complete_transfer,early_risks
from mmlupro_mixed_short_route import EARLY,fit_route
from mmlupro_mixed_training_data import load
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap384-latent-routing-development"
FEATURES = 48


def observe(root, panels):
    folder = root/CAPTURE
    ledger_file = folder/"AUDIT.json"
    proof,manifest = read(ledger_file),read(folder/"manifest.json")
    assert (manifest["status"],manifest["states"],manifest["captures"],manifest["errors"])==("complete",1924,800,0)
    assert proof["registration"]==manifest["registration"] and proof["states"]==1924
    assembled,width = {},None
    for study,p in panels.items():
        index = {key:i for i,key in enumerate(p.keys)}
        rows,seen,charged = {},set(),np.zeros(len(index),dtype=int)
        for file,digest in proof["batches"].items():
            if Path(file).parent.name!=study:
                continue
            path = folder/file
            assert portable_voc.hash_file(path)==digest
            with np.load(path,allow_pickle=False) as a:
                seed = int(a["seed"])
                ordered = a["original_ids"].tolist()
                keys = {(qid,seed) for qid in ordered}
                assert not seen&keys
                seen.update(keys)
                ids = [ordered[int(i)] for i in a["positions"]]
                assert ids==a["ids"].tolist()
                assert [qid for qid in ordered if p.eligible[index[qid,seed],EARLY]]==ids
                ends,tail = a["endpoint"],a["tail"]
                assert ends.shape==tail.shape and len(ends)==len(ids)
                if ids:
                    if width is None:
                        width = ends.shape[1]
                    assert ends.shape[1]==width
                for qid,e,t,length,pad in zip(ids,ends,tail,a["lengths"],a["padded"],strict=True):
                    i = index[qid,seed]
                    assert i not in rows and pad>=length>=384
                    charged[i] = pad
                    rows[i] = e,t
        assert seen==set(p.keys) and (len(seen),len(rows))==EXPECTED[study]
        assert (charged>0).sum()==len(rows)
        assembled[study] = rows,charged
    assert width>0
    projector = np.random.default_rng(384620).standard_normal((width,FEATURES))/np.sqrt(FEATURES)
    stamp = {str(ledger_file.relative_to(root)):portable_voc.hash_file(ledger_file)}
    prepared = {}
    for study,p in panels.items():
        rows,charged = assembled[study]
        side = {mode:np.zeros((len(p.keys),FEATURES)) for mode in ("endpoint","trailing64")}
        for i,(edge,tail) in rows.items():
            for mode,signal in zip(side,(edge,tail),strict=True):
                assert np.isfinite(signal).all()
                scale = np.linalg.norm(signal)
                assert scale>0
                side[mode][i] = (signal/scale)@projector
        paid_ledger = p.ledger.copy()
        paid_ledger[:,:,2] += charged[:,None]
        assert np.array_equal(paid_ledger[:,:,:2],p.ledger[:,:,:2])
        paid = replace(p,ledger=paid_ledger,sources={**p.sources,**stamp})
        prepared[study] = dict(cost_only=paid,
            endpoint=replace(paid,early=np.c_[p.early,side["endpoint"]]),
            trailing64=replace(paid,early=np.c_[p.early,side["trailing64"]]))
    return prepared


def run(root):
    _,matched = load(root)
    actions,original = incorporate(root,matched)
    original["485"] = complete_transfer(root,original["485"])
    labels = (*actions[:EARLY],"readout_384",*actions[EARLY+1:])
    captures = observe(root,original)
    conditions = {"no_capture":original,**{tag:{k:value[tag] for k,value in captures.items()}
        for tag in ("cost_only","endpoint","trailing64")}}
    report = {}
    for tag,panels in conditions.items():
        _,observed = contextualize(panels)
        cohorts = {"477":{"477":observed["477"]},"joint":observed}
        report[tag] = {name:{mode:fit_route(scope,512,labels,late_predictor=continuation_risks,
            early_predictor=predictor) for mode,predictor in (("ridge",None),("risk",early_risks))}
            for name,scope in cohorts.items()}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(results=report,features=FEATURES,
        sources={path:h for modes in captures.values() for path,h in modes["cost_only"].sources.items()},
        runner=portable_voc.hash_file(Path(__file__)),route=portable_voc.hash_file(Path(fit_route.__code__.co_filename)),
        scope="Grouped nested development replay. A fixed random projection is declared before "
        "learning, and each row is normalized individually. The representation uses the physically "
        "available 384 draft. Paid variants count every padded submitted token on all branches. "
        "No new independent data or end-to-end timing."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for variant,cohorts in report.items():
        for panel,routes in cohorts.items():
            for label,outcome in routes.items():
                print(variant,panel,label,{s:(v["correct"],round(v["generated_saving_pct"],3),
                    round(v["total_saving_pct"],3),v["passes"]) for s,v in outcome["by_seed"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
