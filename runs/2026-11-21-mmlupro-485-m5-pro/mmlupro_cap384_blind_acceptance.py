"""Evaluate adopting blind answers after their fixed, already paid requests."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import fit_ridge
from mmlupro_cap384_blind_recourse import NAME as RECOURSE
from mmlupro_cap384_raw_readout import NAME as RAW384
from mmlupro_draft_action_audit import numeric_mention
from mmlupro_initial_cap_checkpoint import checked_batch, controls
from mmlupro_mixed_short_route import EARLY, NAME as MIXED, extend_with_blind, fit_route
from mmlupro_mixed_training_data import load
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import numeric_value


NAME = "mmlupro-cap384-blind-acceptance-development"
PENALTIES = (80.,160.)
THRESHOLDS = (None,0.,.025,.075,.15)


def observations(root, keys, baseline):
    sources,_,_,batches = controls(root,"477")
    raw_folder = root/f"{RAW384}-477-development"
    blind_folder = root/RECOURSE
    receipts = [raw_folder/"AUDIT.json",blind_folder/"AUDIT.json"]
    raw,blind = map(read,receipts)
    assert raw["batches"].keys()==blind["batches"].keys()
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    index = {key:i for i,key in enumerate(keys)}
    seen = set()
    rows = {}
    for name,ids,seed,short,_,_ in batches:
        anchor = sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
        previous = checked_batch(raw_folder/"batches"/name,raw["batches"][name])
        completed = checked_batch(blind_folder/"batches"/name,blind["batches"][name])
        assert (previous["ids"],previous["seed"],previous["source"])==(ids,seed,anchor)
        assert (completed["ids"],completed["seed"],completed["source"])==(ids,seed,anchor)
        for key,body,first,attempt in zip(ids,short["rows"],previous["rows"],completed["rows"],strict=True):
            i = index[key,seed]
            assert i not in seen and (first is None)==(attempt is None)
            seen.add(i)
            if attempt is None:
                continue
            assert first["correct"]==baseline[i]
            old = numeric_value(first["value"])
            original_text = body["answer"]["text"]
            for cap_s,profile in attempt["profiles"].items():
                cap = int(cap_s)
                direct = profile["direct_choice"] is not None
                recourse = profile if direct else profile["readout"]
                value = numeric_value(profile["direct_choice"] if direct else recourse["choice"])
                observed_answer = tokenizer.decode(attempt["draw"]["token_ids"][:cap],skip_special_tokens=True)
                difference = float(abs(value-old)/max(1,abs(value),abs(old)))
                old_support = [numeric_mention(text,[float(old)])[1] for text in (original_text,observed_answer)]
                new_support = [numeric_mention(text,[float(value)])[1] for text in (original_text,observed_answer)]
                margin = recourse.get("margin",0.)
                if value==old:
                    assert int(recourse["correct"])==baseline[i]
                features = [cap,profile["generated"],direct,first["margin"],margin,difference,*old_support,*new_support]
                rows[i,cap] = (int(recourse["correct"]),value!=old,features)
    assert len(rows)==546 and len(seen)==len(keys)
    sources.update({str(p.relative_to(root)):portable_voc.hash_file(p) for p in receipts})
    return sources,rows


def fit_acceptance(features,targets,folds,seeds,issued):
    group = tuple(map(int,np.unique(folds)))
    eligible = issued!=0

    @lru_cache(maxsize=None)
    def forecast(train,held,penalty):
        return fit_ridge(features[np.isin(folds,train)],features[folds==held],
                         targets[np.isin(folds,train)],penalty)

    adopted = np.zeros(len(folds),dtype=bool)
    chosen = {}
    for outer in group:
        training = tuple(x for x in group if x!=outer)
        scope = np.isin(folds,training)
        rankings = []
        for penalty in PENALTIES:
            predictions = np.zeros(len(folds))
            for inner in training:
                fit = tuple(x for x in training if x!=inner)
                predictions[folds==inner] = forecast(fit,inner,penalty)
            for threshold in THRESHOLDS:
                used = np.zeros(len(folds),dtype=bool) if threshold is None else scope&(predictions>threshold)
                gains = [int(targets[used&(seeds==s)].sum()) for s in np.unique(seeds)]
                key = (min(gains),sum(gains),-int(used.sum()))
                rankings.append((key,penalty,threshold))
        _,penalty,threshold = max(rankings,key=lambda row:row[0])
        held = folds==outer
        if threshold is not None:
            adopted[held] = eligible[held]&(forecast(training,outer,penalty)>threshold)
        chosen[outer] = dict(penalty=penalty,threshold=threshold)
    assert not (adopted & ~eligible).any()
    return adopted,chosen


def analyze_panel(panel, choices, names, observations_by_cap, limit):
    rows = np.arange(len(choices))
    current = panel.ledger[rows,choices]
    fallback = panel.ledger[:,EARLY,0]
    issued = np.array([names[i].startswith("after_384_blind_") for i in choices])
    recourse = current[:,0].copy()
    differs = np.zeros(len(choices),dtype=bool)
    native = np.zeros(len(choices),dtype=bool)
    for i in rows[issued]:
        cap = int(names[choices[i]].rsplit("_",1)[-1])
        recourse[i],differs[i],_ = observations_by_cap[i,cap]
        native[i] = (recourse[i]!=fallback[i] and recourse[i]==current[i,0])
    assert np.array_equal(np.where(native,recourse,fallback)[issued],current[issued,0])
    reports = {"existing":current[:,0],"keep_first_after_recourse":np.where(issued,fallback,current[:,0]),
        "label_aware_acceptance":np.where(issued,np.maximum(fallback,recourse),current[:,0])}
    profiles = [(key,observed) for key,observed in observations_by_cap.items() if key[1]<=limit and observed[1]]
    idx = np.array([key[0] for key,_ in profiles])
    labels = np.array([v[0] for _,v in profiles])-fallback[idx]
    requested = np.array([issued[i] and int(names[choices[i]].rsplit("_",1)[-1])==cap
                          for (i,cap),_ in profiles])
    assert int(requested.sum())==int(differs.sum())
    configurations = {}
    post = np.asarray([v[2] for _,v in profiles])
    for tag,features in (("post_readout_only",post),("with_checkpoint_features",np.c_[post,panel.early[idx]])):
        selected,settings = fit_acceptance(features,labels,panel.folds[idx],panel.seeds[idx],requested)
        modified = reports["keep_first_after_recourse"].copy()
        modified[idx[selected]] = recourse[idx[selected]]
        reports[tag] = modified
        configurations[tag] = settings
    results = {}
    for seed in sorted(set(panel.seeds)):
        use = panel.seeds==seed
        raw_counts = Counter()
        for i in rows[issued&use]:
            raw_counts.update(issued=1,disagreed=int(differs[i]),may_correct=int(recourse[i]>fallback[i]),
                              may_spoil=int(recourse[i]<fallback[i]))
        generated,submitted = map(int,current[use,1:].sum(axis=0))
        old,original_gen,original_total = map(int,panel.original[use].sum(axis=0))
        results[int(seed)] = dict(events=raw_counts,generated_saving_pct=100*(1-generated/original_gen),
            total_saving_pct=100*(1-(generated+submitted)/original_total),
            correct={tag:int(answer[use].sum()) for tag,answer in reports.items()},original70_correct=old,
            minimum_correct=old+(int(use.sum())+999)//1000)
    return dict(by_seed=results,configuration=configurations)


def run(root):
    _,panels = load(root)
    panels,names = extend_with_blind(root,panels)
    exposed = panels["477"]
    sources,observed = observations(root,exposed.keys,exposed.ledger[:,EARLY,0])
    reference = root/MIXED/"WITH_BLIND.json"
    reports = {}
    for limit in (112,224):
        choices = []
        baseline = fit_route(panels,limit,names,choices)
        assert json.loads(json.dumps(baseline))==read(reference)["results"][str(limit)]
        assert next(iter(panels))=="477"
        reports[limit] = analyze_panel(exposed,np.asarray(choices[:len(exposed.keys)]),names,observed,limit)
    sources[str(reference.relative_to(root))] = portable_voc.hash_file(reference)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(exposed.keys),trials=len(observed),sources=sources,
        runner_sha256=portable_voc.hash_file(Path(__file__)),results=reports,
        scope="Exposed 477 states with the exact previous out-of-fold issuance. Only the adoption "
        "decision changes. Paid request tokens are identical across adoption rules. Each adoption "
        "score and threshold is learned without its held batch fold. The label-aware upper bound "
        "knows the outcome and cannot issue any additional request. No model inference or new timing."),
        indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    print(json.dumps({limit:r["by_seed"] for limit,r in reports.items()},indent=2),flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
