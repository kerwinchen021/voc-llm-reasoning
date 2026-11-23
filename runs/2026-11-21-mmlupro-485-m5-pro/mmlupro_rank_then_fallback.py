"""Calibrate full Original70 recourse after a cheap learned option rerank."""

import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_option_rank_transfer import NAME as RANK, source_cases, target_cases
from mmlupro_postreadout_transfer import choose, current, historical
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-rank-then-fallback"


def reform(rows,reference,features,picks):
    metrics = {seed:{role:dict(values) for role,values in group.items()} for seed,group in reference.items()}
    bank = {f'{row["id"]}/{row["seed"]}':row for row in features}
    result = []
    for row in rows:
        key = f'{row["id"]}/{row["seed"]}'
        evidence = bank[key]
        before,after = evidence["old"],picks[key]
        assert (before==evidence["target"]) == bool(row["short_correct"])
        correct = int(after==evidence["target"])
        change = correct-row["short_correct"]
        metrics[row["seed"]]["base"]["correct"] += change
        metrics[row["seed"]]["base"]["generated"] += evidence["count"][after]-evidence["count"][before]
        visible = [after!=before,evidence["score"][after]-evidence["score"][before],
                   evidence["count"][after]-evidence["count"][before]]
        result.append(dict(row,gain=row["gain"]-change,short_correct=correct,
                          x={name:np.r_[value,visible] for name,value in row["x"].items()}))
    assert len(result)==len(picks)
    return result,metrics


def run(root):
    rank_path = root/RANK/"AUDIT.json"
    ranking = read(rank_path)
    selected = ranking["selected"]
    method = ranking["experiments"][selected]
    source,source_reference,inputs = historical(root)
    target,target_reference,additional = current(root)
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    source_signals,_,_ = source_cases(root,tokenizer)
    target_signals,_,_ = target_cases(root,tokenizer)
    new_source,new_reference = reform(source,source_reference,source_signals,method["source_picks"])
    new_target,new_evaluation = reform(target,target_reference,target_signals,method["transfer_picks"])
    assert all(new_reference[int(seed)]["base"]["correct"]==row["correct"] for seed,row in method["source_oof"].items())
    assert all(new_evaluation[int(seed)]["base"]["correct"]==row["correct"] for seed,row in method["transfer"].items())
    winner,variants = choose(new_source,new_reference,new_target,new_evaluation)
    inputs.update(additional)
    inputs[str(rank_path.relative_to(root))] = portable_voc.hash_file(rank_path)
    report = dict(rerank=selected,selected_fallback=winner,variants=variants,sources=inputs,
        runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,
        scope="Exposed development. Original70 recourse is fit and priced only on historical MMLU-Pro. "
              "That model sees out-of-fold ranker decisions during training. Both components transfer to "
              "the different MMLU development panel. Include reranked output length and the full fallback "
              "bill. Whole-policy timing is not measured.")
    output = root/NAME
    output.mkdir(exist_ok=True)
    path = output/"AUDIT.json"
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    temp.replace(path)
    print(json.dumps(dict(rerank=selected,fallback=winner,
                          transfer={name:value["transfer"] for name,value in variants.items()}),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
