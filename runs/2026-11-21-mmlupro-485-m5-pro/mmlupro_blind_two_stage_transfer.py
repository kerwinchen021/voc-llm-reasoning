"""Transfer a costed 112/224-token continuation and answer-selection policy."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_author_blind_fallback import NAME as RECENT
from mmlupro_blind_acceptance_transfer import blind_record, predicted_gain
from mmlupro_cap384_blind_recourse import NAME as HISTORIC
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_postreadout_transfer import PENALTIES, current, fit, historical
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import numeric_value
import portable_voc


NAME = "mmlu-author-dev-blind-two-stage-transfer"
THRESHOLDS = (0.,.05,.1,.2,.35,float("inf"))
VIEWS = ("paired_margins","paired_drafts","paired_scores")


def value(profile):
    choice = profile["direct_choice"]
    return numeric_value(choice if choice is not None else profile["readout"]["choice"])


def paired(first, drawn, tokenizer):
    low = blind_record(first,drawn,112,tokenizer)
    high = blind_record(first,drawn,224,tokenizer)
    early,late = (drawn["profiles"][str(cap)] for cap in (112,224))
    assert early["submitted"]==late["submitted"]==drawn["prompt_tokens"]
    left,right = value(early),value(late)
    more = late["generated"]-early["generated"]
    assert more>=0
    if not more:
        assert left==right and low["generated"]==high["generated"] and low["submitted"]==high["submitted"]
    late_readout = late.get("readout")
    extra_output = more+(late_readout["generated"] if more and late_readout else 0)
    if more:
        extra_input = drawn["prompt_tokens"]+early["generated"]+(late_readout["submitted"] if late_readout else 0)
    else:
        extra_input = 0
    late_features = {view:np.r_[high["design"][view],low["design"][view],left==right,more] for view in VIEWS}
    return dict(id=first["id"],seed=first["seed"],group=first["group"],low=low,high=high,late=late_features,
        more=more,early_margin=(early.get("readout") or {}).get("margin",None),
        extra_output=extra_output,extra_input=extra_input)


CONTINUATION = (
    ("stop_112",lambda row:False),
    ("disagreement",lambda row:row["low"]["disagree"]),
    ("low_margin",lambda row:row["early_margin"] is not None and row["early_margin"]<.2),
    ("low_margin_disagreement",lambda row:row["early_margin"] is not None
        and row["early_margin"]<.4 and row["low"]["disagree"]),
    ("continue_224",lambda row:True),
)


def metrics(rows,reference,continued,adopted):
    by_seed = {}
    for seed,details in reference.items():
        selected = [(row,expand,action) for row,expand,action in zip(rows,continued,adopted,strict=True) if row["seed"]==seed]
        old,base = details["original"],details["base"]
        deltas = [r["low" if action==1 else "high"]["gain"] for r,_,action in selected if action]
        correct = base["correct"]+sum(deltas)
        generated = base["generated"]+sum(r["low"]["generated"]+(r["extra_output"] if expand else 0)
                                            for r,expand,_ in selected)
        submitted = base["submitted"]+sum(r["low"]["submitted"]+(r["extra_input"] if expand else 0)
                                            for r,expand,_ in selected)
        by_seed[seed] = dict(correct=correct,original_correct=old["correct"],delta_pp=100*(correct-old["correct"])/old["n"],
            generated=generated,submitted=submitted,generated_saving_pct=100*(1-generated/old["generated"]),
            total_saving_pct=100*(1-(generated+submitted)/(old["generated"]+old["submitted"])),
            starts=len(selected),continuations=int(sum(expand for _,expand,_ in selected)),
            accepted_112=int(sum(action==1 for _,_,action in selected)),
            accepted_224=int(sum(action==2 for _,_,action in selected)),
            corrections=sum(value>0 for value in deltas),regressions=sum(value<0 for value in deltas),
            passes=(correct-old["correct"])*1000>=old["n"] and 2*generated<=old["generated"])
    return by_seed


def choose(rows,continuation,estimate,threshold):
    continued = np.array([row["more"]>0 and continuation(row) for row in rows],dtype=bool)
    low = np.array([row["low"]["disagree"] for row in rows]) & (estimate[:,0]>threshold)
    high = continued & np.array([row["high"]["disagree"] for row in rows]) & (estimate[:,1]>threshold)
    adopted = np.where(high & (~low | (estimate[:,1]>estimate[:,0])),2,np.where(low,1,0))
    return continued,adopted


def fit_assessment(source,source_base,target,target_base):
    folds = np.asarray([int(sha256(item["group"].encode()).hexdigest()[:8],16)%5 for item in source])
    bound = {}
    for item,fold in zip(source,folds,strict=True):
        assert bound.setdefault(item["id"],fold)==fold
    selection = {}
    for view in VIEWS:
        features = (np.asarray([row["low"]["design"][view] for row in source]),
                    np.asarray([row["late"][view] for row in source]))
        target_features = (np.asarray([row["low"]["design"][view] for row in target]),
                           np.asarray([row["late"][view] for row in target]))
        subsets = (np.array([row["low"]["disagree"] for row in source]),
                   np.array([row["more"]>0 and row["high"]["disagree"] for row in source]))
        labels = (np.asarray([[row["low"]["gain"]] for row in source]),
                  np.asarray([[row["high"]["gain"]] for row in source]))
        candidates = []
        for penalty in PENALTIES:
            estimates = np.empty((len(source),2))
            for i in range(2):
                for fold in sorted(set(folds)):
                    test = folds==fold
                    training = subsets[i] & ~test
                    assert training.any()
                    estimates[test,i] = predicted_gain(features[i][test],fit(
                        features[i][training],labels[i][training],penalty))
            for j,(label,trigger) in enumerate(CONTINUATION):
                for threshold in THRESHOLDS:
                    resumed,selected = choose(source,trigger,estimates,threshold)
                    results = metrics(source,source_base,resumed,selected)
                    saving = min(r["generated_saving_pct"] for r in results.values())
                    score = min(r["delta_pp"] for r in results.values())
                    if saving>=50:
                        candidates.append((score,saving,-j,penalty,threshold,results))
        score,saving,neg_trigger,penalty,threshold,calibration = max(candidates,key=lambda item:item[:5])
        fitted = [fit(x[subset],y[subset],penalty) for x,y,subset in zip(features,labels,subsets,strict=True)]
        estimates = np.empty((len(target),2))
        for i in range(2):
            estimates[:,i] = predicted_gain(target_features[i],fitted[i])
        name,trigger = CONTINUATION[-neg_trigger]
        resumed,adopted = choose(target,trigger,estimates,threshold)
        selection[view] = dict(continuation=name,penalty=penalty,
            threshold=None if not np.isfinite(threshold) else threshold,
            source_min_accuracy_pp=score,source_min_generation_saving_pct=saving,
            source_oof=calibration,transfer=metrics(target,target_base,resumed,adopted))
    best = max(selection,key=lambda label:(selection[label]["source_min_accuracy_pp"],
                                            selection[label]["source_min_generation_saving_pct"],-VIEWS.index(label)))
    return best,selection


def run(root):
    source,source_base,inputs = historical(root)
    target,target_base,next_inputs = current(root)
    assert {row["id"] for row in source}.isdisjoint(row["id"] for row in target)
    old = root/HISTORIC
    old_file = old/"AUDIT.json"
    archive = read(old_file)
    drawn = {}
    for name,digest in archive["batches"].items():
        record = checked_receipt(old/"batches"/name,digest)
        for key,row in zip(record["ids"],record["rows"],strict=True):
            if row is not None:
                identity = key,record["seed"]
                assert identity not in drawn
                drawn[identity] = row
    current_file = root/RECENT/"AUDIT.json"
    recent = read(current_file)["cases"]
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    train = [paired(row,drawn[(row["id"],row["seed"])],tokenizer) for row in source]
    held = [paired(row,recent[f'{row["id"]}/{row["seed"]}'],tokenizer) for row in target]
    chosen,variants = fit_assessment(train,source_base,held,target_base)
    inputs.update(next_inputs)
    inputs.update({str(path.relative_to(root)):portable_voc.hash_file(path) for path in (old_file,current_file)})
    audit = dict(selected=chosen,experiments=variants,source_cases=len(train),transfer_cases=len(held),
        sources=inputs,runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
        scope="Development replay using archived blind 224 traces and physically measured 112/224 readouts. "
              "Every state starts a blind solve. When continuing, charge the full re-submitted context and "
              "the already paid 112 readout, then charge incremental generation and the later readout. "
              "Choose continuation using the 112-stage signals, and final acceptance only after the selected "
              "stage. Source calibration keeps both seeds and physical batches together. Target outcomes are "
              "not used to choose the rule. No new generation or end-to-end timing.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    path = folder/"AUDIT.json"
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    pending.replace(path)
    print(json.dumps(dict(selected=chosen,experiments=variants),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
