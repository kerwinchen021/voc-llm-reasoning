"""Train an option ranker from already-paid readouts and transfer across development sources."""

from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_author_cap_development import NAME as MAIN
from mmlupro_author_postreadout_capture import NAME as CAPTURE
from mmlupro_draft_action_audit import numeric_mention
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_incremental_readout_development import NAME as SCORES
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import grade_answer, numeric_value
import portable_voc


NAME = "mmlu-author-dev-option-rank-transfer"
DETERMINISTIC = ("number_shape","text_support","combined")
WEIGHTS = (0.,.125,.25,.5,1.,2.)
PENALTIES = (20.,80.)
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?")


def item(row,choices,score,answer,key,seed,group,tokenize):
    numbers = [numeric_value(value) for value in choices]
    assert len(set(numbers))==len(numbers)==len(score) and len(numbers)>=2
    old = int(np.argmax(score))
    assert choices[old]==answer
    correct = [grade_answer(r"\boxed{"+value+"}",row["answer"],row["grader"]).correct for value in choices]
    assert sum(correct)==1
    count = [len(tokenize.encode(value+"}",add_special_tokens=False).ids) for value in choices]
    text = row["draft_text"]
    last_numbers = []
    for candidate in NUMBER.findall(text[-180:]):
        try:
            if len(candidate)<80:
                last_numbers.append(numeric_value(candidate))
        except (ValueError,ZeroDivisionError):
            continue
    sorted_numbers = sorted(numbers)
    typical = sorted_numbers[len(sorted_numbers)//2]
    log_sizes = [float(np.log1p(abs(float(number)))) for number in numbers]
    normalized = np.asarray(score)-max(score)
    shape,mention = [],[]
    for index,(number,size) in enumerate(zip(numbers,log_sizes,strict=True)):
        shape.append([normalized[index],count[index]-min(count),size-np.median(log_sizes),np.sign(float(number)),
                      sorted_numbers.index(number)/(len(numbers)-1),number>typical,number.denominator==1])
        literal = [numeric_mention(piece,[float(number)])[1] for piece in (text,text[-280:],text[-120:])]
        mention.append([normalized[index],*literal,bool(last_numbers and number==last_numbers[-1]),
                        sum(item==number for item in last_numbers[-5:])])
    shape,mention = map(np.asarray,(shape,mention))
    return dict(id=key,seed=seed,group=group,old=old,target=correct.index(True),count=count,score=np.asarray(score),
                features=dict(number_shape=shape,text_support=mention,combined=np.c_[shape,mention[:,1:]]))


def source_cases(root,tokenizer):
    near,ranks = (root/name/"AUDIT.json" for name in (NEAR,SCORES))
    reference = read(near)
    scoring = read(ranks)
    assert scoring["source_sha256"]==portable_voc.hash_file(near)
    history,questions,seeds,groups = controls(root,"477")
    assert reference["registration"]["sources"]["477"]==history
    assert reference["registration"]["tokenizer"]==portable_voc.hash_file(portable_voc.MODEL.with_name("tokenizer.json"))
    collected = []
    for name,ids,seed,_,source,_ in groups:
        relative = f"477/{name}"
        record = checked_receipt(root/NEAR/relative,reference["batches"][relative])
        raw = sha256(json.dumps(source["rows"],sort_keys=True).encode()).hexdigest()
        assert (record["ids"],record["source"],record["seed"])==(ids,raw,seed)
        drafts = prefix_rows(source["rows"],432,tokenizer)
        for key,chunk,prior in zip(ids,drafts,record["arms"]["432"]["rows"],strict=True):
            if prior is None:
                continue
            scores = scoring["cases"][f"{key}/{seed}"]["draft_scores"]
            question = questions[key]
            case = item(dict(question,draft_text=chunk["answer"]["text"]),options(question["question"]),
                        scores,prior["value"],key,seed,name.split("-")[0],tokenizer)
            assert case["count"][case["old"]]==prior["generated"]
            assert int(case["old"]==case["target"])==prior["correct"]
            collected.append(case)
    assert len(collected)==scoring["states"]==221
    full = {int(seed):dict(base=data["direct_432"],original=data["original70"]) for seed,data in reference["by_seed"].items()
            if int(seed) in seeds}
    return collected,full,{str(path.relative_to(root)):portable_voc.hash_file(path) for path in (near,ranks)}


def target_cases(root,tokenizer):
    source = root/MAIN
    obs = root/CAPTURE
    base_file,trace = source/"AUDIT.json",obs/"AUDIT.json"
    base,observed = read(base_file),read(trace)
    assert observed["binding"]["development_sha256"]==portable_voc.hash_file(base_file)
    raw_cohort = source/"cohort.jsonl"
    assert portable_voc.hash_file(raw_cohort)==base["binding"]["roster_sha256"]
    questions = {row["id"]:row for row in map(json.loads,raw_cohort.read_text().splitlines())}
    data = []
    for name,digest in observed["receipts"].items():
        block = checked_receipt(obs/"batches"/name,digest)
        assert base["batches"][name]==block["source"]
        for row in block["rows"]:
            key,seed = row["id"],row["seed"]
            data.append(item(dict(questions[key],draft_text=row["draft_text"]),row["options"],row["scores"],
                             row["raw_value"],key,seed,name.split("-")[0],tokenizer))
    assert len(data)==observed["observations"]==43
    full = {int(seed):dict(base=values["native432"],original=values["original70"]) for seed,values in base["by_seed"].items()}
    return data,full,{str(path.relative_to(root)):portable_voc.hash_file(path) for path in (base_file,trace)}


def fit(cases,view,penalty):
    differences = np.concatenate([item["features"][view][item["target"]]-np.delete(
                                  item["features"][view],item["target"],axis=0) for item in cases],axis=0)
    scale = np.maximum(differences.std(axis=0),.1)
    design = (differences/scale).clip(-8.,8.)
    coeff = np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.sum(axis=0))
    return scale,coeff


def scores(item,view,state):
    scale,coeff = state
    return (item["features"][view]/scale).clip(-8.,8.)@coeff


def outcome(cases,full,choice):
    rows = {}
    for seed,details in full.items():
        original,base = details["original"],details["base"]
        corrections = regressions = changes = tokens = 0
        for sample,index in zip(cases,choice,strict=True):
            if sample["seed"]!=seed:
                continue
            corrections += int(sample["old"]!=sample["target"] and index==sample["target"])
            regressions += int(sample["old"]==sample["target"] and index!=sample["target"])
            changes += int(sample["old"]!=index)
            tokens += sample["count"][index]-sample["count"][sample["old"]]
        correct = base["correct"]+corrections-regressions
        generated = base["generated"]+tokens
        submitted = base["submitted"]
        rows[seed] = dict(correct=correct,original_correct=original["correct"],delta_pp=100*(correct-original["correct"])/original["n"],
            corrected=corrections,regressed=regressions,changes=changes,generated=generated,submitted=submitted,
            generated_saving_pct=100*(1-generated/original["generated"]),
            total_saving_pct=100*(1-(generated+submitted)/(original["generated"]+original["submitted"])),
            passes=(correct-original["correct"])*1000>=original["n"] and 2*generated<=original["generated"])
    return rows


def choose(source,source_full,target,target_full):
    folds = [int(sha256(item["group"].encode()).hexdigest()[:8],16)%5 for item in source]
    groups = {}
    for row,fold in zip(source,folds,strict=True):
        assert groups.setdefault(row["id"],fold)==fold
    variants = {}
    for view in DETERMINISTIC:
        grid = []
        for penalty in PENALTIES:
            fitted = {fold:fit([row for row,f in zip(source,folds,strict=True) if f!=fold],view,penalty)
                      for fold in set(folds)}
            decision = [scores(row,view,fitted[fold]) for row,fold in zip(source,folds,strict=True)]
            for weight in WEIGHTS:
                selected = [int(np.argmax(row["score"]+weight*estimate)) for row,estimate in zip(source,decision,strict=True)]
                status = outcome(source,source_full,selected)
                saving = min(row["generated_saving_pct"] for row in status.values())
                if saving>=50:
                    grid.append((min(row["delta_pp"] for row in status.values()),saving,-weight,penalty,status))
        accuracy,saving,negative,penalty,source_oof = max(grid,key=lambda candidate:candidate[:4])
        weight = -negative
        fitted = fit(source,view,penalty)
        selected = [int(np.argmax(row["score"]+weight*scores(row,view,fitted))) for row in target]
        source_fits = {fold:fit([row for row,f in zip(source,folds,strict=True) if f!=fold],view,penalty)
                       for fold in set(folds)}
        source_picks = [int(np.argmax(row["score"]+weight*scores(row,view,source_fits[fold])))
                        for row,fold in zip(source,folds,strict=True)]
        assert source_oof==outcome(source,source_full,source_picks)
        variants[view] = dict(source_min_accuracy_delta_pp=accuracy,source_min_generation_saving_pct=saving,
            source_oof=source_oof,weight=weight,penalty=penalty,transfer=outcome(target,target_full,selected),
            source_picks={f'{row["id"]}/{row["seed"]}':index for row,index in zip(source,source_picks,strict=True)},
            transfer_picks={f'{row["id"]}/{row["seed"]}':index for row,index in zip(target,selected,strict=True)})
    selected = max(variants,key=lambda key:(variants[key]["source_min_accuracy_delta_pp"],
                                           variants[key]["source_min_generation_saving_pct"],-DETERMINISTIC.index(key)))
    return selected,variants


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    source,source_full,inputs = source_cases(root,tokenizer)
    target,target_full,next_inputs = target_cases(root,tokenizer)
    assert {item["id"] for item in source}.isdisjoint(item["id"] for item in target)
    selected,variants = choose(source,source_full,target,target_full)
    audit = dict(selected=selected,source_cases=len(source),target_cases=len(target),experiments=variants,
        sources={**inputs,**next_inputs},runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
        scope="Reuse paid option logits. Train pairwise option ranking only on historical MMLU-Pro batches. "
              "Apply weights and rules to the separate MMLU development batch receipts. New choice charges "
              "its own measured tokenizer length. No new inference or whole-policy timing.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    path = folder/"AUDIT.json"
    pending = path.with_suffix(".next")
    pending.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    pending.replace(path)
    print(json.dumps(dict(selected=selected,experiments=variants),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
