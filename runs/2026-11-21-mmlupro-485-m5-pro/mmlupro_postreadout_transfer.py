"""Fit a cost-sensitive Original70 fallback on MMLU-Pro and transfer it to MMLU development."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_transfer_fit import features
from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_author_postreadout_capture import NAME as OBSERVED
from mmlupro_draft_action_audit import draft_features, numeric_mention
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_incremental_readout_development import NAME as VECTORS
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_near_cap_readout import NAME as NEAR, prefix_rows
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from voc_baseline.grading import numeric_value
import portable_voc


NAME = "mmlu-author-dev-postreadout-transfer"
PENALTIES = (20.,80.)
PRICES = (0.,.00005,.000125,.00025,.0005,.001,.002,.004,float("inf"))
VIEWS = ("margin","question","draft","score_vector","combined")


def design(problem,text,values,value,scores,generated,prefix_cost):
    assert len(values)==len(scores) and values[int(np.argmax(scores))]==value
    numbers = [float(numeric_value(item)) for item in values]
    chosen = float(numeric_value(value))
    s = np.sort(scores)[::-1]
    probabilities = np.exp(s-s[0])
    probabilities /= probabilities.sum()
    margin = np.array([s[0]-s[1]])
    score_vector = np.r_[margin,s[0],s.mean(),s.std(),s[0]-s[-1],probabilities[0],
        -np.sum(probabilities*np.log(probabilities+1e-30)),len(values)]
    prompt_only = features(problem)
    d = draft_features({"answer":{"text":text,"finish_reason":"length"}},numbers)
    n = [numeric_mention(piece,[chosen])[1] for piece in (text,text[-280:],text[-120:])]
    draft = np.r_[margin,generated,prefix_cost,d,n]
    return dict(margin=margin,question=np.r_[margin,prompt_only],draft=draft,score_vector=score_vector,
                combined=np.r_[prompt_only,draft,score_vector[1:]])


def historical(root):
    near = root / NEAR / "AUDIT.json"
    vectors_path = root / VECTORS / "AUDIT.json"
    audits,vectors = read(near),read(vectors_path)
    assert vectors["source_sha256"] == portable_voc.hash_file(near)
    stamp,questions,seeds,batches = controls(root,"477")
    assert audits["registration"]["sources"]["477"] == stamp
    token_path = portable_voc.MODEL.with_name("tokenizer.json")
    assert audits["registration"]["tokenizer"] == portable_voc.hash_file(token_path)
    tokenizer = Tokenizer.from_file(str(token_path))
    rows = []
    for name,ids,seed,_,source,reference in batches:
        key = f"477/{name}"
        proof = checked_receipt(root / NEAR / key,audits["batches"][key])
        trace_sha = sha256(json.dumps(source["rows"],sort_keys=True).encode()).hexdigest()
        assert (proof["ids"],proof["seed"],proof["source"])==(ids,seed,trace_sha)
        drafts = prefix_rows(source["rows"],432,tokenizer)
        for item,draft,paid,base in zip(ids,drafts,proof["arms"]["432"]["rows"],reference["rows"],strict=True):
            if paid is None:
                continue
            cached = vectors["cases"][f"{item}/{seed}"]
            assert cached["expected"] == paid["value"]
            assert (draft["id"],base["problem_id"],base["seed"]) == (item,item,seed)
            vectors_ = design(questions[item],draft["answer"]["text"],options(questions[item]["question"]),
                paid["value"],cached["draft_scores"],len(draft["answer"]["token_ids"]),len(draft["state"]["reasoning"]))
            rows.append(dict(id=item,seed=seed,group=name.split("-")[0],x=vectors_,
                gain=int(base["correct"])-paid["correct"],generation=base["output_tokens"],
                submitted=base["input_tokens_submitted"],short_value=paid["value"],short_correct=paid["correct"]))
    assert len(rows)==vectors["states"]==221
    overall = {int(seed):{label:summary[arm] for label,arm in (("base","direct_432"),("original","original70"))}
               for seed,summary in audits["by_seed"].items() if int(seed) in seeds}
    return rows,overall,{str(file.relative_to(root)):portable_voc.hash_file(file) for file in (near,vectors_path)}


def current(root):
    source = root / OBSERVED
    observed = read(source/"AUDIT.json")
    state = read(source/"manifest.json")
    first_dir = root / PRIMARY
    first_file = first_dir / "AUDIT.json"
    first = read(first_file)
    assert (state["status"],state["states"],state["errors"]) == ("complete",43,0)
    assert observed["receipts"] == state["receipts"]
    assert observed["binding"]["development_sha256"] == portable_voc.hash_file(first_file)
    questions = {row["id"]:row for row in map(json.loads,(first_dir/"cohort.jsonl").read_text().splitlines())}
    rows = []
    for name,digest in observed["receipts"].items():
        trace = checked_receipt(source/"batches"/name,digest)
        receipt = checked_receipt(first_dir/"batches"/name,trace["source"])
        assert first["batches"][name] == trace["source"] and trace["seed"] == receipt["seed"]
        seed = trace["seed"]
        original,native = ({row.get("id",row.get("problem_id")):row for row in receipt["arms"][label]["rows"]}
                           for label in ("original70","native432"))
        for item in trace["rows"]:
            key = item["id"]
            paid = native[key]
            base = original[key]
            assert item["raw_value"] == paid["raw_readout"]["value"]
            vectors_ = design(questions[key],item["draft_text"],item["options"],item["raw_value"],item["scores"],
                              item["draft_generated"],item["prefix_generated"])
            rows.append(dict(id=key,seed=seed,group=name.split("-")[0],x=vectors_,
                gain=int(base["correct"])-paid["correct"],generation=base["output_tokens"],
                submitted=base["input_tokens_submitted"],short_value=item["raw_value"],short_correct=paid["correct"]))
    assert len(rows)==observed["observations"]==43
    overall = {int(seed):dict(base=summary["native432"],original=summary["original70"])
               for seed,summary in first["by_seed"].items()}
    return rows,overall,{str(file.relative_to(root)):portable_voc.hash_file(file) for file in
                         (source/"AUDIT.json",first_file)}


def fit(x,y,penalty):
    mean,scale = x.mean(axis=0),x.std(axis=0)
    scale = np.maximum(scale,.1)
    standard = ((x-mean)/scale).clip(-6.,6.)
    center = y.mean(axis=0)
    gram = standard.T@standard + penalty*np.eye(x.shape[1])
    coefficient = np.linalg.solve(gram,standard.T@(y-center))
    return mean,scale,center,coefficient


def predict(x, fitted):
    mean,scale,center,coef = fitted
    result = center+((x-mean)/scale).clip(-6.,6.)@coef
    return result[:,0]/np.maximum(100.,result[:,1])


def report(rows,overall,picks):
    out = {}
    for seed,data in overall.items():
        old,base = data["original"],data["base"]
        chosen = [row for row,use in zip(rows,picks,strict=True) if use and row["seed"]==seed]
        result = Counter(gain=sum(r["gain"] for r in chosen),
                         additional_generation=sum(r["generation"] for r in chosen),
                         additional_submission=sum(r["submitted"] for r in chosen))
        correct = base["correct"]+result["gain"]
        gen = base["generated"]+result["additional_generation"]
        submit = base["submitted"]+result["additional_submission"]
        n = old["n"]
        out[seed] = dict(correct=correct,original_correct=old["correct"],base_correct=base["correct"],
            delta_pp=100*(correct-old["correct"])/n,generated=gen,submitted=submit,
            generated_saving_pct=100*(1-gen/old["generated"]),
            total_saving_pct=100*(1-(gen+submit)/(old["generated"]+old["submitted"])),calls=len(chosen),
            improved=sum(r["gain"]>0 for r in chosen),regressed=sum(r["gain"]<0 for r in chosen),
            passes=(correct-old["correct"])*1000>=n and 2*gen<=old["generated"])
    return out


def choose(train,train_base,transfer,transfer_base):
    folds = np.array([int(sha256(row["group"].encode()).hexdigest()[:8],16)%5 for row in train])
    assert len({(row["id"],row["seed"]) for row in train})==len(train)
    group_ids = {}
    for row,fold in zip(train,folds,strict=True):
        assert group_ids.setdefault(row["id"],fold)==fold
    y = np.asarray([[row["gain"],row["generation"]] for row in train])
    variants = {}
    for view in VIEWS:
        x = np.asarray([row["x"][view] for row in train])
        target = np.asarray([row["x"][view] for row in transfer])
        results = []
        for penalty in PENALTIES:
            out_of_fold = np.empty(len(train))
            for fold in sorted(set(folds)):
                test = folds==fold
                out_of_fold[test] = predict(x[test],fit(x[~test],y[~test],penalty))
            for price in PRICES:
                observed = report(train,train_base,out_of_fold>price)
                savings = min(row["generated_saving_pct"] for row in observed.values())
                accuracy = min(row["delta_pp"] for row in observed.values())
                results.append((savings>=50,accuracy,savings,price,penalty,observed))
        eligible = [row for row in results if row[0]]
        _,acc,saving,price,penalty,observed = max(eligible,key=lambda row:row[:5])
        fitted = fit(x,y,penalty)
        prediction = predict(target,fitted)
        chosen = prediction>price
        selected_cases = [[row["id"],row["seed"]] for row,keep in zip(transfer,chosen,strict=True) if keep]
        variants[view] = dict(calibration=observed,transfer=report(transfer,transfer_base,chosen),
            selected_cases=selected_cases,
            score=dict(worst_accuracy_delta_pp=acc,worst_generated_saving_pct=saving),
            penalty=penalty,price=None if not np.isfinite(price) else price)
    winner = max(variants,key=lambda key:tuple(variants[key]["score"].values())+(-VIEWS.index(key),))
    return winner,variants


def run(root):
    train,train_base,source1 = historical(root)
    transfer,transfer_base,source2 = current(root)
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in transfer)
    winner,experiments = choose(train,train_base,transfer,transfer_base)
    report_data = dict(train_cases=len(train),transfer_cases=len(transfer),winner=winner,
        experiments=experiments,sources={**source1,**source2},
        runner_sha256=portable_voc.hash_file(Path(__file__)),independent=False,model_run=False,
        scope="Train and calibrate only on previously exposed MMLU-Pro 477. Physical batches keep both "
              "seeds together during calibration. Apply the chosen configuration to the disjoint 96-question "
              "MMLU development source. The only new action is a full Original70 fallback, with the first "
              "short path and all fallback generation and submission paid. No new inference or timing.")
    folder = root / NAME
    folder.mkdir(exist_ok=True)
    path = folder/"AUDIT.json"
    stage = path.with_suffix(".next")
    stage.write_text(json.dumps(report_data,indent=2,allow_nan=False)+"\n")
    stage.replace(path)
    print(json.dumps(dict(selected=winner, transfer={key:v["transfer"] for key,v in experiments.items()}),indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
