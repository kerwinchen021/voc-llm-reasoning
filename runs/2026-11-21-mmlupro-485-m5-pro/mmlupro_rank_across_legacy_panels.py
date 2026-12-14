"""Tune option reranking by holding out entire historical development sources."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_legacy_readout_vectors import NAME as LEGACY
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_option_rank_transfer import DETERMINISTIC, PENALTIES, WEIGHTS, fit, item, outcome, scores
from mmlupro_option_rank_transfer import source_cases, target_cases
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-rank-across-legacy"


def legacy_cases(root,tokenizer):
    old = root/NEAR
    receipt_file = old/"AUDIT.json"
    vector_file = root/LEGACY/"AUDIT.json"
    receipt = read(receipt_file)
    vectors = read(vector_file)
    assert vectors["source_sha256"]==portable_voc.hash_file(receipt_file)
    source,questions,seeds,batches = controls(root,"485")
    assert receipt["registration"]["sources"]["485"]==source
    archived = []
    for name,ids,seed,_,trace,_ in batches:
        asset = f"485/{name}"
        saved = checked_receipt(old/asset,receipt["batches"][asset])
        digest = sha256(json.dumps(trace["rows"],sort_keys=True).encode()).hexdigest()
        assert (saved["ids"],saved["seed"],saved["source"])==(ids,seed,digest)
        for key,draft,paid in zip(ids,prefix_rows(trace["rows"],432,tokenizer),
                                  saved["arms"]["432"]["rows"],strict=True):
            if paid is None:
                continue
            record = vectors["cases"][f"{key}/{seed}"]
            question = questions[key]
            assert record["expected"]==paid["value"]
            case = item(dict(question,draft_text=draft["answer"]["text"]),options(question["question"]),
                record["draft_scores"],paid["value"],key,seed,name.split("-")[0],tokenizer)
            assert case["count"][case["old"]]==paid["generated"]
            assert int(case["old"]==case["target"])==paid["correct"]
            archived.append(case)
    assert len(archived)==vectors["states"]==481
    summary = {int(seed):dict(base=stats["direct_432"],original=stats["original70"])
               for seed,stats in receipt["by_seed"].items() if int(seed) in seeds}
    return archived,summary,{str(path.relative_to(root)):portable_voc.hash_file(path) for path in
                             (receipt_file,vector_file)}


def select(register,target,target_full):
    configurations = []
    for view in DETERMINISTIC:
        for penalty in PENALTIES:
            fitted = {name:fit(cases,view,penalty) for name,(cases,_) in register.items()}
            for weight in WEIGHTS:
                assessments = {}
                for left,(cases,full) in register.items():
                    other, = [state for name,state in fitted.items() if name!=left]
                    picks = [int(np.argmax(row["score"]+weight*scores(row,view,other))) for row in cases]
                    assessments[left] = outcome(cases,full,picks)
                results = [row for per_seed in assessments.values() for row in per_seed.values()]
                saving = min(row["generated_saving_pct"] for row in results)
                accuracy = min(row["delta_pp"] for row in results)
                if saving>=50:
                    configurations.append((accuracy,saving,-weight,penalty,view,assessments))
    if not configurations:
        raise ValueError("No price-compatible source configuration was found.")
    accuracy,saving,negative,penalty,view,validation = max(
        configurations,key=lambda row:row[:4]+(-DETERMINISTIC.index(row[4]),))
    weight = -negative
    fitted = [fit(cases,view,penalty) for cases,_ in register.values()]
    picks = [int(np.argmax(row["score"]+weight*np.mean([scores(row,view,model) for model in fitted],axis=0)))
             for row in target]
    return dict(view=view,weight=weight,penalty=penalty,worst_source_delta_pp=accuracy,
                worst_source_generation_saving_pct=saving,source_holdouts=validation,
                target=outcome(target,target_full,picks),
                target_ranks={f'{row["id"]}/{row["seed"]}':choice for row,choice in zip(target,picks,strict=True)})


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    earlier,earlier_full,one = source_cases(root,tokenizer)
    legacy,legacy_full,two = legacy_cases(root,tokenizer)
    target,target_full,three = target_cases(root,tokenizer)
    sets = [{row["id"] for row in cohort} for cohort in (earlier,legacy,target)]
    assert all(sets[i].isdisjoint(sets[j]) for i in range(len(sets)) for j in range(i))
    result = select({"477":(earlier,earlier_full),"485":(legacy,legacy_full)},target,target_full)
    audit = dict(source_cases={"477":len(earlier),"485":len(legacy)},target_cases=len(target),result=result,
                 source_sha256={**one,**two,**three},runner_sha256=portable_voc.hash_file(Path(__file__)),
                 independent=False,model_run=False,
                 scope="Choose ranking hyperparameters by holding out each entire archived MMLU-Pro source. "
                       "Then average the two fitted rankers and transfer to the separate author MMLU development "
                       "questions. No target scores inform calibration. Reuse paid readouts and charge the "
                       "selected option length. No independent validation or whole-policy timing.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    output = folder/"AUDIT.json"
    draft = output.with_suffix(".next")
    draft.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    draft.replace(output)
    print(json.dumps({key:value for key,value in result.items() if key!="target_ranks"},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
