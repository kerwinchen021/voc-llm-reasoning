"""Calibrate reranked Original70 recourse against entire held development sources."""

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
from mmlupro_option_rank_transfer import fit as rank_fit, scores, source_cases, target_cases
from mmlupro_postreadout_transfer import PENALTIES, PRICES, VIEWS, current, design, fit, historical, predict, report
from mmlupro_rank_across_legacy_panels import NAME as RANK, legacy_cases
from mmlupro_rank_then_fallback import reform
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlu-author-dev-rank-recourse-cross-source"


def observed485(root,tokenizer):
    near = root/NEAR/"AUDIT.json"
    vectors = root/LEGACY/"AUDIT.json"
    archive,observations = read(near),read(vectors)
    assert observations["source_sha256"]==portable_voc.hash_file(near)
    source,questions,seeds,batches = controls(root,"485")
    assert archive["registration"]["sources"]["485"]==source
    rows = []
    for filename,ids,seed,_,raw,reference in batches:
        key = f"485/{filename}"
        saved = checked_receipt(root/NEAR/key,archive["batches"][key])
        digest = sha256(json.dumps(raw["rows"],sort_keys=True).encode()).hexdigest()
        assert (saved["ids"],saved["seed"],saved["source"]) == (ids,seed,digest)
        for key,draft,paid,base in zip(ids,prefix_rows(raw["rows"],432,tokenizer),
                                     saved["arms"]["432"]["rows"],reference["rows"],strict=True):
            if paid is None:
                continue
            info = observations["cases"][f"{key}/{seed}"]
            assert paid["value"] == info["expected"] and (draft["id"],base["problem_id"],base["seed"]) == (key,key,seed)
            vectors_ = design(questions[key],draft["answer"]["text"],options(questions[key]["question"]),
                paid["value"],info["draft_scores"],len(draft["answer"]["token_ids"]),len(draft["state"]["reasoning"]))
            rows.append(dict(id=key,seed=seed,group=filename.split("-")[0],x=vectors_,short_value=paid["value"],
                             short_correct=paid["correct"],gain=int(base["correct"])-paid["correct"],
                             generation=base["output_tokens"],submitted=base["input_tokens_submitted"]))
    assert len(rows)==observations["states"]
    full = {int(seed):dict(base=summary["direct_432"],original=summary["original70"])
            for seed,summary in archive["by_seed"].items() if int(seed) in seeds}
    return rows,full,{str(path.relative_to(root)):portable_voc.hash_file(path) for path in (near,vectors)}


def recourse_grid(sources,target,reference):
    configurations = []
    for view in VIEWS:
        x = {label:np.asarray([row["x"][view] for row in rows]) for label,(rows,_) in sources.items()}
        y = {label:np.asarray([[row["gain"],row["generation"]] for row in rows])
             for label,(rows,_) in sources.items()}
        for penalty in PENALTIES:
            models = {label:fit(x[label],y[label],penalty) for label in sources}
            predicted = {label:predict(x[label],other)
                         for label in sources for name,other in models.items() if name!=label}
            for price in PRICES:
                validations = {label:report(rows,base,predicted[label]>price) for label,(rows,base) in sources.items()}
                worst = min(value["delta_pp"] for result in validations.values() for value in result.values())
                savings = min(value["generated_saving_pct"] for result in validations.values() for value in result.values())
                if savings>=50:
                    configurations.append((worst,savings,price,penalty,view,validations,models))
    worst,saving,price,penalty,view,validations,models = max(configurations,key=lambda row:row[:4]+(-VIEWS.index(row[4]),))
    xt = np.asarray([row["x"][view] for row in target])
    estimation = np.mean([predict(xt,model) for model in models.values()],axis=0)
    return dict(view=view,penalty=penalty,price=None if not np.isfinite(price) else price,
                worst_source_accuracy_pp=worst,worst_source_generation_saving_pct=saving,source_holdouts=validations,
                target=report(target,reference,estimation>price))


def run(root):
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    rank_file = root/RANK/"AUDIT.json"
    ranks = read(rank_file)["result"]
    source,source_base,input1 = historical(root)
    legacy,legacy_base,input2 = observed485(root,tokenizer)
    target,target_base,input3 = current(root)
    rank_477,_,_ = source_cases(root,tokenizer)
    rank_485,_,_ = legacy_cases(root,tokenizer)
    rank_target,_,_ = target_cases(root,tokenizer)
    view,penalty,weight = ranks["view"],ranks["penalty"],ranks["weight"]
    transferred = {}
    for label,ours,theirs,rows,full in (
            ("477",rank_477,rank_485,source,source_base),("485",rank_485,rank_477,legacy,legacy_base)):
        fitted = rank_fit(theirs,view,penalty)
        picks = {f'{row["id"]}/{row["seed"]}':int(np.argmax(row["score"]+weight*scores(row,view,fitted))) for row in ours}
        transferred[label] = reform(rows,full,ours,picks)
        assert all(transferred[label][1][int(seed)]["base"]["correct"]==result["correct"]
                   for seed,result in ranks["source_holdouts"][label].items())
    selected_target,reference = reform(target,target_base,rank_target,ranks["target_ranks"])
    result = recourse_grid(transferred,selected_target,reference)
    audit = dict(rerank=ranking_summary(ranks),result=result,
                 source_sha256={**input1,**input2,**input3,str(rank_file.relative_to(root)):portable_voc.hash_file(rank_file)},
                 runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,model_run=False,
                 scope="Development only. Hold out whole source populations to choose rerank and recourse "
                       "configurations without target MMLU results. Both source fits predict the target and "
                       "their ranks are averaged. Price the entire fallback and charge the reranked answer.")
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    output = folder/"AUDIT.json"
    stage = output.with_suffix(".next")
    stage.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    stage.replace(output)
    print(json.dumps({label:value for label,value in result.items() if label!="source_holdouts"},indent=2))


def ranking_summary(result):
    return {key:result[key] for key in ("view","weight","penalty","worst_source_delta_pp")}


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
