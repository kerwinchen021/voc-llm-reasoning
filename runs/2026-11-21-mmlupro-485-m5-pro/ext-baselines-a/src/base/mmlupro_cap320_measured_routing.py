"""Learn when to use the measured answer at 320 or continue the same draft."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap320_early_routing import continuation_plans
from mmlupro_cap320_raw_readout import NAME as RAW320, STATE_COUNTS, input_batches
from mmlupro_cap384_raw_readout import check_receipt, request_budget
from mmlupro_cap512_joint_routing import decision_features
from mmlupro_draft_action_audit import numeric_mention, stage_replay
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_mixed_action_headroom import data_477, data_485
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap320-measured-routing-development"


def acquire_table(root, study, keys):
    sources,questions,_,batches = controls(root,study)
    folder = root/f"{RAW320}-{study}-development"
    audit = read(folder/"AUDIT.json")
    manifest = read(folder/"manifest.json")
    expected_states,expected_calls = STATE_COUNTS[study]
    assert (manifest["status"],manifest["errors"],manifest["states"],manifest["readouts"])==(
        "complete",0,expected_states,expected_calls)
    assert audit["registration"]==manifest["registration"] and audit["registration"]["sources"]==sources
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    data = {}
    for name,ids,seed,prefix,anchor,physical,short,_ in input_batches(root,study,batches,tokenizer):
        acquired = checked_batch(folder/"batches"/name,audit["batches"][name])
        assert (acquired["ids"],acquired["seed"],acquired["source"])==(ids,seed,anchor)
        fixed = reconcile(physical or short,tokenizer)
        fold = sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        fraction = sum(r is not None for r in acquired["rows"])/len(ids)
        for qid,row,receipt,fallback in zip(ids,prefix,acquired["rows"],fixed,strict=True):
            key = (qid,seed)
            assert key not in data
            problem = questions[qid]
            draft = row["answer"]
            assert (receipt is not None)==((draft or {}).get("finish_reason")=="length")
            features,_ = decision_features(problem,{"answer":draft},True)
            raw,overhead,post = fallback,(0,0),(0.,0.,0.)
            if receipt is not None:
                check_receipt(receipt,request_budget(row,problem,tokenizer),problem)
                overhead = receipt["generated"],receipt["submitted"]
                raw = (receipt["correct"],receipt["base_out"]+overhead[0],receipt["base_in"]+overhead[1])
                selected = float(numeric_value(receipt["value"]))
                post = (receipt["margin"],numeric_mention(draft["text"],[selected])[1],
                         numeric_mention(draft["text"][-280:],[selected])[1])
            data[key] = raw, overhead, fold, features, fraction, post, receipt is not None
    assert set(data)==set(keys) and len(data)==expected_states
    sources[str((folder/"AUDIT.json").relative_to(root))] = portable_voc.hash_file(folder/"AUDIT.json")
    raw,overhead,folds,features,pressure,post,capped = map(np.asarray,zip(*(data[k] for k in keys),strict=True))
    assert int(capped.sum())==expected_calls
    assert np.isfinite(features).all() and np.isfinite(post).all()
    by_question = dict(zip((qid for qid,_ in keys),folds,strict=True))
    assert all(f==by_question[k] for (k,_),f in zip(keys,folds,strict=True))
    for seed,result in audit["by_seed"].items():
        group = [s==int(seed) for _,s in keys]
        saved = result["raw_320"]
        assert raw[group].sum(axis=0).tolist()==[saved[k] for k in ("correct","generated","submitted")]
    return sources,raw,overhead,folds,features,pressure,post,capped


def load(root, studies):
    sources,panels = {},{}
    names = None
    providers = {"477":data_477,"485":data_485}
    for study in studies:
        source = providers[study]
        existing,keys,ledger,available,original,seeds = source(root)
        stamp,raw,overhead,folds,features,pressure,post,capped = acquire_table(root,study,keys)
        sources.update(existing)
        sources.update(stamp)
        labels,records,allowed = continuation_plans(ledger,available,raw,capped)
        labels[0] = "raw_320"
        if names is None:
            names = labels
        assert labels==names
        panels[study] = dict(records=records,allowed=allowed,original=original,seeds=seeds,folds=folds,
                             features=features,pressure=pressure,post=post,overhead=overhead)
    return sources,names,panels


def test_policy(names, panel, limit, after_readout):
    width = len(names) if limit==512 else len(names)-1
    records = panel["records"][:,:width].copy()
    signal = panel["features"]
    if after_readout:
        records[:,1:,1:] += panel["overhead"][:,None,:]
        signal = np.c_[signal,panel["post"]]
    tests = dict(draft=signal,draft_with_batch_fraction=np.c_[signal,panel["pressure"]])
    seeds = panel["seeds"]
    return stage_replay(names[:width],tests,records[:,:,0],records[:,:,1],records[:,:,2],
                        panel["allowed"][:,:width],panel["original"],panel["folds"],seeds,
                        study_seeds=tuple(map(int,np.unique(seeds))))


def run(root, only_477):
    sources,names,panels = load(root,("477",) if only_477 else ("477","485"))
    populations = {"477":panels["477"]}
    if not only_477:
        populations["joint"] = {field:np.concatenate([panel[field] for panel in panels.values()])
                                for field in panels["477"]}
    tests = {}
    for population,panel in populations.items():
        tests[population] = {str(limit):{
            "choose_before_readout":test_policy(names,panel,limit,False),
            "choose_after_paid_readout":test_policy(names,panel,limit,True),
        } for limit in (224,512)}
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    target = folder/("477_ONLY.json" if only_477 else "AUDIT.json")
    staged = target.with_suffix(".next")
    staged.write_text(json.dumps(dict(states={k:len(p["seeds"]) for k,p in panels.items()},sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        policy_runner=portable_voc.hash_file(Path(stage_replay.__code__.co_filename)),
        results=tests,scope="Nested development replay with whole questions and batches in one fold. "
        "Before-readout policies use only the raw checkpoint. After-readout policies may use the "
        "observed margin and number mentions and charge the readout before any continuation. "
        "Later plans use their own observed truncation status at the later checkpoint. All outcomes and "
        "input and generated token costs use the measured components. No new independent data or timing."),
        indent=2)+"\n")
    staged.replace(target)
    for population,specs in tests.items():
        for limit,modes in specs.items():
            for mode,report in modes.items():
                print(population,limit,mode,{setting:{s:[row["correct"],
                    round(row["generated_saving_pct"],2),round(row["total_saving_pct"],2)]
                    for s,row in v["by_seed"].items()} for setting,v in report["nested"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--only-477",action="store_true")
    args = parser.parse_args()
    run(args.root,args.only_477)
