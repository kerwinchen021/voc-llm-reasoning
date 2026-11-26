"""Add independently collected, already exposed 485-panel states only to 477-panel training folds."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap512_continuation import READOUT_MARGIN, account
from mmlupro_cap512_joint_routing import INDEPENDENT, decision_features
from mmlupro_cap512_pooled_risk import NAME as POOLED, continuation_risks
from mmlupro_cap512_raw_readout import ACTIONS as READOUT_ACTIONS, NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_cap512_transfer_panel import FOLLOW_UP, NAME as ACQUISITION
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read, recover
import portable_voc
from voc_baseline.grading import grade_answer


NAME = "mmlupro-cap512-transfer-routing-development"


def record_controls(totals, block, original, tokenizer):
    ids = block["ids"]
    seed = block["seed"]
    assert [(row["problem_id"],row["seed"]) for row in original["rows"]]==[(key,seed) for key in ids]
    gold = [row["correct"] for row in original["rows"]]
    input_sizes = {}
    for name in ("original70","short_cap","base"):
        arm = original if name=="original70" else block[name]
        rows = arm["rows"]
        if name!="original70":
            assert [(row["id"],row["seed"]) for row in rows]==[(key,seed) for key in ids]
            input_sizes[name] = [recover(row,tokenizer) for row in rows]
            assert sum(input_sizes[name])==arm["submitted"]
            assert sum(row["output_tokens"] for row in rows)==arm["generated"]
        grades = [row["correct"] for row in rows]
        totals[seed,name].update(questions=len(ids),correct=sum(grades),
            generated=arm["generated"],total=arm["generated"]+arm["submitted"],
            seconds=arm["wall"] if name=="original70" else arm["seconds"],
            corrected=sum(a and not b for a,b in zip(grades,gold,strict=True)),
            spoiled=sum(b and not a for a,b in zip(grades,gold,strict=True)))
    return input_sizes["base"]


def summarize_controls(totals, historical):
    output = {}
    for seed, arms in historical.items():
        baseline = totals[int(seed),"original70"]
        n = baseline["questions"]
        published = arms["original70"]
        assert n==485 and baseline["correct"]==published["correct"]
        assert baseline["generated"]==round(n*published["generated_per_question"])
        assert baseline["total"]==round(n*published["total_tokens_per_question"])
        assert np.isclose(baseline["seconds"]/n,published["measured_seconds_per_question"])
        output[seed] = {}
        for label,name in (("original70","original70"),("initial_cap_384","short_cap"),("initial_cap_512","base")):
            arm = totals[int(seed),name]
            assert arm["questions"]==n and arm["correct"]-baseline["correct"]==arm["corrected"]-arm["spoiled"]
            output[seed][label] = dict(correct=arm["correct"],accuracy_pct=100*arm["correct"]/n,
                accuracy_delta_pp=100*(arm["correct"]-baseline["correct"])/n,
                paired_corrected=arm["corrected"],paired_spoiled=arm["spoiled"],
                generated_per_question=arm["generated"]/n,total_tokens_per_question=arm["total"]/n,
                generated_saving_pct=100*(1-arm["generated"]/baseline["generated"]),
                total_saving_pct=100*(1-arm["total"]/baseline["total"]),
                measured_seconds_per_question=arm["seconds"]/n)
    return output


def training_rows(block, input_sizes, tokenizer, records, categories):
    for i,(key,row,submitted,readout) in enumerate(zip(
            block["ids"],block["base"]["rows"],input_sizes,block["readouts"],strict=True)):
        capped = (row.get("answer") or {}).get("finish_reason")=="length"
        assert (readout is not None)==capped
        if not capped:
            continue
        subject = records[key]
        early,_ = decision_features(subject,{"answer":row["answer"]},True)
        fallback = (row["correct"],row["output_tokens"],submitted)
        outcomes = [fallback]
        for cap in FOLLOW_UP:
            continuation = block["continuations"][str(cap)][i]
            assert continuation is not None
            outcomes.extend(account(row,continuation,submitted))
        answer = r"\boxed{"+readout["value"]+"}"
        assert readout["correct"]==grade_answer(answer,subject["answer"],subject["grader"]).correct
        assert readout["base_out"]==row["ledger"]["prefix"]+row["ledger"]["answer"]
        assert readout["base_in"]==recover({"state":row["state"],"answer":row["answer"]},tokenizer)
        extra_in,extra_out = readout["submitted"],readout["generated"]
        adopted = (readout["correct"],readout["base_out"]+extra_out,readout["base_in"]+extra_in)
        rejected = (fallback[0],fallback[1]+extra_out,fallback[2]+extra_in)
        outcomes.extend((adopted,adopted if readout["margin"]>=READOUT_MARGIN else rejected))
        yield np.r_[early,[subject["category"]==category for category in categories]],outcomes


def matched_action_differences(summary, labels, outcomes):
    observed = dict(zip(labels,outcomes,strict=True))
    for baseline in ("fixed_512","readout_112","readout_224","long_readout_512"):
        control = observed[baseline]
        for action in READOUT_ACTIONS:
            hit,generated,submitted = observed[action]
            summary[baseline][action].update(states=1,corrected=int(hit>control[0]),
                spoiled=int(hit<control[0]),generated_delta=int(generated-control[1]),
                submitted_delta=int(submitted-control[2]))


def additional_training(root,labels,categories):
    folder = root/ACQUISITION
    proof,manifest = (read(folder/name) for name in ("ACQUISITION.json","manifest.json"))
    assert (manifest["status"],manifest["states"],manifest["errors"])==("complete",970,0)
    assert proof["registration"]==manifest["registration"] and len(proof["batches"])==122
    plan = portable_voc.verify_inputs(portable_voc.CROSS,proof["registration"]["cross_registration"])
    cohort = portable_voc.CROSS.with_name("cohort485.jsonl")
    records = {r["id"]:r for r in map(json.loads,cohort.read_text().splitlines())}
    tokenizer = Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    historical_path = root/"AUDIT_BY_SEED.json"
    assert portable_voc.hash_file(historical_path)==proof["registration"]["prior_exposure"]
    historical = read(historical_path)
    references = {Path(path).name:(path,digest) for path,digest in historical["batch_sha256"].items()}
    assert references.keys()==proof["batches"].keys()
    controls = defaultdict(Counter)
    readouts = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    states,design,costs = set(),[],[]
    for name,digest in sorted(proof["batches"].items()):
        path = folder/"batches"/name
        assert portable_voc.hash_file(path)==digest
        block = read(path)
        historical_batch,expected = references[name]
        assert portable_voc.hash_file(root/historical_batch)==expected
        earlier = read(root/historical_batch)
        assert (earlier["ids"],earlier["seed"])==(block["ids"],block["seed"])
        input_sizes = record_controls(controls,block,earlier["arms"]["original70"],tokenizer)
        pairs = {(key,block["seed"]) for key in block["ids"]}
        assert len(pairs)==len(block["ids"]) and states.isdisjoint(pairs)
        states.update(pairs)
        for features,outcomes in training_rows(block,input_sizes,tokenizer,records,categories):
            matched_action_differences(readouts[block["seed"]],labels,outcomes)
            design.append(features)
            costs.append(outcomes)
    assert states=={(key,seed) for key in plan["ids"] for seed in plan["seeds"]} and len(design)==manifest["capped"]
    return (np.asarray(design),np.asarray(costs),proof,summarize_controls(controls,historical["metrics_by_seed"]),
            readouts)


def transferred_risk(x,ledger,allowed,labels,external_x,external_y):
    assert 0<external_y.shape[1]<=len(labels) and external_y.shape[2]==ledger.shape[2]
    padding = ledger.shape[1]-external_y.shape[1]
    padded = np.concatenate((external_y,np.zeros((len(external_y),padding,3),dtype=ledger.dtype)),axis=1)
    extra_legal = np.broadcast_to(np.arange(ledger.shape[1])<external_y.shape[1],padded.shape[:2])
    combined = continuation_risks(np.concatenate((ledger,padded)),labels)
    all_x = np.concatenate((x,external_x))
    all_allowed = np.concatenate((allowed,extra_legal))
    extra = np.arange(len(x),len(all_x))

    def predict(design,train,held,available,arms,penalty):
        assert design is x and available is allowed
        return combined(all_x,np.r_[train,extra],held,all_allowed,arms,penalty)

    return predict


def run(root):
    began = perf_counter()
    raw_path = root/RAW
    sources,batches,keys,labels,panel,_ = load_raw_panel(root,read(raw_path/"ACQUISITION.json"))
    design,raw,ledger,allowed,original,folds,seeds = panel
    cohort = REG.with_name("cohort477.jsonl")
    early,categories = add_categories(raw,keys,cohort)
    late,_ = add_categories(design,keys,cohort)
    extra_x,extra_y,acquisition,controls,readouts = additional_training(root,labels,categories)
    predictor = separate_risks(ledger[:,0,0],True)
    cutoff = len(labels)-len(READOUT_ACTIONS)
    assert labels[cutoff:]==READOUT_ACTIONS
    core = np.r_[np.arange(cutoff),np.arange(len(labels),ledger.shape[1])]

    def evaluate_transfer(menu, records, enabled, observations):
        estimate = transferred_risk(early,records,enabled,menu,extra_x,observations)
        return evaluate(design,early,records,enabled,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=estimate,
            restart_panel=(late,records,enabled),restart_predictor=predictor,restart_penalties=PENALTIES,
            actions=(*menu,*INDEPENDENT),continuation_labels=menu)

    result = evaluate_transfer(labels[:cutoff],ledger[:,core],allowed[:,core],extra_y[:,:cutoff])
    readout_results = dict(
        no_transfer=read(raw_path/"AUDIT.json")["result"],
        transfer_without_readout_labels=evaluate_transfer(labels,ledger,allowed,extra_y[:,:cutoff]),
        transfer_with_readout_labels=evaluate_transfer(labels,ledger,allowed,extra_y))
    prior = root/POOLED/"AUDIT.json"
    transfer = root/ACQUISITION/"ACQUISITION.json"
    sources.update({str(p.relative_to(root)):portable_voc.hash_file(p) for p in (prior,transfer,raw_path/"AUDIT.json")})
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    audit = folder/"AUDIT.next"
    audit.write_text(json.dumps(dict(states=len(keys),batches=batches,extra_training_states=len(extra_x),
        by_seed_external=acquisition["source_by_seed"],sources=sources,result=result,reference=read(prior)["pooled"],
        measured_readout_vs_paired_actions=readouts,expanded_readout_menu=readout_results,
        measured_initial_cap_controls=controls,
        control_scope="Paired by question and seed on the exposed 485 panel. Both caps meter the complete "
        "control policy through fallback and readout. 384 precedes 512 within each new batch; Original70 "
        "timings come from the separately measured archived run.",
        seconds=perf_counter()-began,runner_sha256=portable_voc.hash_file(Path(__file__)),
        scope="Previously exposed 485-panel capped drafts enter only continuation training. All inner price "
        "calibration and held assessment use the original 477-panel batches. Both question seeds stay in one "
        "fold. The expanded menu compares the same 485 states with and without their direct readout labels. "
        "Candidate generation records are physical; the new decisions are developed offline."),indent=2)+"\n")
    audit.replace(folder/"AUDIT.json")
    print(json.dumps({variant:{seed:[row["correct"],row["generated_saving_pct"],row["total_saving_pct"]]
                             for seed,row in report["residual_correction"].items()}
                      for variant,report in {"transfer_continuation_menu":result,**readout_results}.items()},indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
