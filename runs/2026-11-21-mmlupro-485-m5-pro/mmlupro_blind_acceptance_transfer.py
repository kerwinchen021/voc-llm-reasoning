"""Learn when to accept a paid blind answer, then assess on separate MMLU development questions."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_author_blind_fallback import NAME as MEASURED
from mmlupro_cap384_blind_recourse import NAME as ARCHIVE
from mmlupro_draft_action_audit import numeric_mention
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_postreadout_transfer import PENALTIES, current, fit, historical
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import numeric_value
import portable_voc


NAME = "mmlu-author-dev-blind-acceptance-transfer"
CAPS = (112,224)
THRESHOLDS = (0.,.05,.1,.2,.35,.5,float("inf"))
VIEWS = ("paired_margins","paired_drafts","paired_scores")


def blind_record(first,observation,cap,tokenizer):
    profile = observation["profiles"][str(cap)]
    direct = profile["direct_choice"]
    side = profile if direct else profile["readout"]
    value = direct or side["choice"]
    generated = profile["generated"]+(side["generated"] if not direct else 0)
    submitted = profile["submitted"]+(side["submitted"] if not direct else 0)
    old,new = [float(numeric_value(item)) for item in (first["short_value"],value)]
    draft = tokenizer.decode(observation["draw"]["token_ids"][:cap],skip_special_tokens=True)
    support = [numeric_mention(piece,[number])[1] for piece in (draft,draft[-160:]) for number in (old,new)]
    basics = np.r_[first["x"]["margin"],side.get("margin",0.),bool(direct),generated,
                   np.sign(old)==np.sign(new),np.log1p(abs(old-new)),
                   support]
    return dict(id=first["id"],seed=first["seed"],group=first["group"],gain=side["correct"]-first["short_correct"],
        disagree=numeric_value(first["short_value"])!=numeric_value(value),
        generated=generated,submitted=submitted,design=dict(paired_margins=basics,
            paired_drafts=np.r_[basics,first["x"]["draft"][1:],len(draft.split()),draft.count("=")],
            paired_scores=np.r_[basics,first["x"]["score_vector"][1:]]))


def summarize(rows,reference,accepted):
    result = {}
    for seed,total in reference.items():
        before,original = total["base"],total["original"]
        paid = [item for item in rows if item["seed"]==seed]
        chosen = [item for item,adopt in zip(rows,accepted,strict=True) if adopt and item["seed"]==seed]
        corrected = sum(r["gain"]>0 for r in chosen)
        regressed = sum(r["gain"]<0 for r in chosen)
        correct = before["correct"]+corrected-regressed
        generated = before["generated"]+sum(row["generated"] for row in paid)
        submitted = before["submitted"]+sum(row["submitted"] for row in paid)
        result[seed] = dict(correct=correct,original_correct=original["correct"],paid=len(paid),
            answers_changed=len(chosen),corrected=corrected,regressed=regressed,generated=generated,submitted=submitted,
            delta_pp=100*(correct-original["correct"])/original["n"],
            generated_saving_pct=100*(1-generated/original["generated"]),
            total_saving_pct=100*(1-(generated+submitted)/(original["generated"]+original["submitted"])),
            passes=(correct-original["correct"])*1000>=original["n"] and 2*generated<=original["generated"])
    return result


def predicted_gain(x,fitted):
    mean,scale,center,weights = fitted
    return (center+((x-mean)/scale).clip(-6.,6.)@weights)[:,0]


def transfer_rank(rows,scores):
    result = {}
    by_seed = sorted({row["seed"] for row in rows})
    for seed in by_seed:
        chosen = [(row,score) for row,score in zip(rows,scores,strict=True)
                  if row["seed"]==seed and row["disagree"]]
        wins = [score for row,score in chosen if row["gain"]>0]
        rest = [score for row,score in chosen if row["gain"]<=0]
        pairs = len(wins)*len(rest)
        result[seed] = dict(disagreements=len(chosen),available_corrections=len(wins),
            pairwise_rank_accuracy=(sum((a>b)+.5*(a==b) for a in wins for b in rest)/pairs) if pairs else None,
            max_estimated_gain=float(max(score for _,score in chosen)) if chosen else None)
    return result


def select(train,reference,observed,transfer_reference):
    variants = {}
    for cap in CAPS:
        rows = train[cap]
        folds = np.array([int(sha256(row["group"].encode()).hexdigest()[:8],16)%5 for row in rows])
        by_question = {}
        for row,fold in zip(rows,folds,strict=True):
            assert by_question.setdefault(row["id"],fold)==fold
        eligible = np.array([row["disagree"] for row in rows])
        actual = np.array([row["disagree"] for row in observed[cap]])
        y = np.array([[row["gain"]] for row in rows])
        candidates = []
        for view in VIEWS:
            x = np.asarray([row["design"][view] for row in rows])
            for penalty in PENALTIES:
                oof = np.empty(len(rows))
                for fold in sorted(set(folds)):
                    test = folds==fold
                    subset = eligible & ~test
                    assert subset.any()
                    oof[test] = predicted_gain(x[test],fit(x[subset],y[subset],penalty))
                for threshold in THRESHOLDS:
                    metric = summarize(rows,reference,eligible & (oof>threshold))
                    saving = min(stat["generated_saving_pct"] for stat in metric.values())
                    accuracy = min(stat["delta_pp"] for stat in metric.values())
                    candidates.append((saving>=50,accuracy,saving,threshold,penalty,view,metric))
        qualified = [row for row in candidates if row[0]]
        if not qualified:
            continue
        _,accuracy,saving,threshold,penalty,view,diagnostic = max(qualified,key=lambda row:row[:5]+(-VIEWS.index(row[5]),))
        x = np.asarray([row["design"][view] for row in rows])
        target = np.asarray([row["design"][view] for row in observed[cap]])
        fitted = fit(x[eligible],y[eligible],penalty)
        estimate = predicted_gain(target,fitted)
        adopted = actual & (estimate>threshold)
        variants[cap] = dict(view=view,threshold=None if not np.isfinite(threshold) else threshold,penalty=penalty,
            source_min_accuracy_pp=accuracy,source_min_generation_saving_pct=saving,source_calibration=diagnostic,
            transfer=summarize(observed[cap],transfer_reference,adopted),
            transfer_if_always_adopt=summarize(observed[cap],transfer_reference,actual),
            retrospective_rank=transfer_rank(observed[cap],estimate))
    selected = max(variants,key=lambda cap:(variants[cap]["source_min_accuracy_pp"],
                                           variants[cap]["source_min_generation_saving_pct"],-cap))
    return selected,variants


def run(root):
    source,reference,inputs = historical(root)
    target,transfer_reference,next_inputs = current(root)
    assert {row["id"] for row in source}.isdisjoint(row["id"] for row in target)
    old = root/ARCHIVE
    old_file = old/"AUDIT.json"
    registered = read(old_file)
    status = read(old/"manifest.json")
    assert status["status"]=="complete" and status["attempts"]==registered["attempts"]==273
    historic_draws = {}
    for name,digest in registered["batches"].items():
        trace = checked_receipt(old/"batches"/name,digest)
        for key,answer in zip(trace["ids"],trace["rows"],strict=True):
            if answer is not None:
                historic_draws[(key,trace["seed"])] = answer
    newer = root/MEASURED/"AUDIT.json"
    completed = read(newer)
    assert len(completed["cases"])==43 and completed["independent"] is False
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    train = {cap:[blind_record(row,historic_draws[(row["id"],row["seed"])],cap,tokenizer)
                  for row in source] for cap in CAPS}
    hold = {cap:[blind_record(row,completed["cases"][f'{row["id"]}/{row["seed"]}'],cap,tokenizer)
                 for row in target] for cap in CAPS}
    selected,variants = select(train,reference,hold,transfer_reference)
    inputs.update(next_inputs)
    inputs.update({str(path.relative_to(root)):portable_voc.hash_file(path) for path in (old_file,newer)})
    audit = dict(selected_cap=selected,candidates=variants,sources=inputs,source_cases=len(source),
                 transfer_cases=len(target),runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
                 elapsed_inference_measured=False,
                 scope="All marked truncations pay for the blind branch and its score readout. The acceptance rule "
                       "sees only signals available after both answers. The model and acceptance cutoff are "
                       "calibrated on whole two-seed batches of MMLU-Pro 477, then applied to the distinct MMLU "
                       "development source. No target measurements are used for training or cutoff choice.")
    output = root/NAME
    output.mkdir(exist_ok=True)
    path = output/"AUDIT.json"
    staged = path.with_suffix(".next")
    staged.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    staged.replace(path)
    print(json.dumps(dict(selected_cap=selected,candidates=variants),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
