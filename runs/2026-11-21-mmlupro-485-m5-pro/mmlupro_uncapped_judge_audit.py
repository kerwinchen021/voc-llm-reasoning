"""Evaluate costed correction rules before and after the numerical dispute is observed."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import ARMS, proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge import STYLES
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


RULES=("accept", "average", "agree", "strong")


def ready(score, rule):
    forward, backward = score["forward"],score["backward"]
    if rule=="average":
        return forward+backward>0
    if rule=="agree":
        return min(forward,backward)>0
    if rule=="strong":
        return forward+backward>=2
    raise ValueError(rule)


def incumbent(row, saved, submitted):
    base=(int(row["correct"]),row["output_tokens"],submitted)
    if saved is None:
        return base
    if not saved["complete"]:
        return (base[0],base[1]+saved["generated"],base[2]+saved["submitted"])
    work=row["ledger"]["prefix"]+row["ledger"]["answer"]
    input_cost=len(row["state"]["prompt"])+2*saved["submitted"]-row["ledger"]["answer"]
    return (saved["correct"],work+saved["generated"],input_cost)


def corrected(base, trial, dispute, style, rule):
    if trial is None:
        return base,False,0,0
    gen,inp=base[1]+trial["generated"],base[2]+trial["submitted"]
    if rule=="accept":
        return (trial["correct"],gen,inp),True,0,0
    if dispute is None:
        return (base[0],gen,inp),False,0,0
    vote=dispute[style]
    alter=bool(ready(vote,rule))
    return ((trial["correct"] if alter else base[0],gen+vote["generated"],inp+vote["submitted"]),
            alter,vote["generated"],vote["submitted"])


def run(root):
    reference,primary,resume,corrections,judge=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-bounded-correction-development",
        "mmlupro-uncapped-judge-development"))
    paths=[folder/name for folder,name in ((reference,"AUDIT.json"),(primary,"AUDIT.json"),
        (resume,"ACQUISITION.json"),(corrections,"AUDIT.json"),(judge,"ACQUISITION.json"))]
    a,b,c,d,e=map(read,paths)
    assert read(judge/"manifest.json")["status"]=="complete"
    assert e["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_uncapped_judge.py"))
    assert all(portable_voc.hash_file(root/name/"AUDIT.json")==digest for name,digest in e["registration"]["inputs"].items())
    cohort={x["id"]:x for x in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    inputs=audit_v60(root)
    baseline=[]
    design=[]
    folds=[]
    seed_values=[]
    seen={}
    menu=[(arm,style,rule) for arm in ARMS for style in STYLES for rule in RULES if rule!="accept"]
    menu += [(arm,None,"accept") for arm in ARMS]
    names={action:"/".join(str(item) for item in action if item) for action in menu}
    outputs=defaultdict(list)
    available=defaultdict(list)
    diagnostic=defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    times=defaultdict(lambda: dict.fromkeys(STYLES,0.))
    for name,digest in sorted(e["batches"].items()):
        files=[folder/"batches"/name for folder in (reference,primary,resume,corrections,judge)]
        assert list(map(portable_voc.hash_file,files))==[
            a["verified_batches"][name],b["batch_hashes"][name],c["batches"][name],d["batches"][name],digest]
        orig,fast,continued,alternatives,judged=map(read,files)
        ids,seed=fast["ids"],fast["seed"]
        assert all((v["ids"],v["seed"])==(ids,seed) for v in (orig,continued,alternatives,judged))
        for style,seconds in judged["seconds"].items():
            times[seed][style]+=seconds
        group=name.split("-",1)[0]
        fold=sha256(("draft-action-v1|"+group).encode()).digest()[0]%5
        for i,(qid,old,row) in enumerate(zip(ids,orig["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(old["problem_id"],old["seed"])==(row["id"],row["seed"])
            assert (qid,seed) not in seen and seen.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            seen[qid,seed]=fold
            folds.append(fold)
            seed_values.append(seed)
            alternative=continued["arms"]["resume"][0][i]
            base=incumbent(row,alternative,inputs[name][i])
            outputs["continue_if_capped"].append(base)
            available["continue_if_capped"].append(True)
            baseline.append((old["correct"],old["output_tokens"],old["output_tokens"]+old["input_tokens_submitted"]))
            offered=options(cohort[qid]["question"])
            values=[float(numeric_value(v)) for v in offered]
            late=row.get("late_readout") or {}
            prior=proposal(row["accepted"],offered)
            boxed=proposal((row["answer"] or {}).get("text",""),offered)
            design.append(np.r_[features(cohort[qid]),draft_features(row,values),prefix_features(row,values),
                                bool(late),late.get("margin",0.),boxed is not None,prior is not None,
                                boxed is not None and boxed==prior])
            for action in menu:
                arm,style,rule=action
                trial=alternatives["arms"][arm][0][i] if alternative is None else None
                dispute=judged["arms"][arm][i]
                if trial is not None:
                    assert (dispute is not None)==(prior is not None and trial["choice"]!=prior)
                else:
                    assert dispute is None
                branch,alter,judge_gen,judge_in=corrected(base,trial,dispute,style,rule)
                outputs[names[action]].append(branch)
                available[names[action]].append(trial is not None)
                if trial is not None:
                    item=diagnostic[names[action]][seed]
                    item["triggered"]+=1
                    item["disputes"]+=dispute is not None
                    item["accepted"]+=alter and dispute is not None
                    item["gains"]+=branch[0]>base[0]
                    item["losses"]+=branch[0]<base[0]
                    item["judge_inputs"]+=judge_in
                    item["judge_outputs"]+=judge_gen
    assert len(seen)==954 and set(folds)==set(range(5))
    results={}
    for mode,selected in (
        ("raw",[names[item] for item in menu if item[2]=="accept"]),
        *((style,[names[item] for item in menu if item[1]==style]) for style in STYLES),
        ("optional_judge",list(names.values())),
    ):
        labels=["continue_if_capped",*selected]
        data=np.array([outputs[name] for name in labels]).transpose(2,1,0)
        allowed=np.column_stack([available[name] for name in labels])
        results[mode]=stage_replay(labels,{"pre_correction":np.array(design)},*data,allowed,
                                   np.array(baseline),np.array(folds),np.array(seed_values))
    previous=read(resume/"AUDIT.json")["results"]["always_resume_then_uncapped_correction"]["incumbent"]
    for seed,result in results["raw"]["incumbent"].items():
        for key in ("correct","generated_saving_pct","total_saving_pct"):
            assert previous[str(seed)][key]==result[key]
    partial=dict(registration=e["registration"],runner_sha256=portable_voc.hash_file(Path(__file__)),
        replay_library_sha256=portable_voc.hash_file(Path(stage_replay.__code__.co_filename)),
        source_sha256=portable_voc.hash_file(paths[-1]), states=len(seen),batches=len(e["batches"]),
        disputes=e["disputes"],component_seconds_by_seed=times,post_correction_diagnostic=diagnostic,results=results,
        scope="Only exposed development states. Initial answer at the cap keeps the previous fixed resume rule. "
        "Prediction before optional correction uses only signals from the short route; no correction text or judge output "
        "can trigger a trial. Each action fixes an optional post-correction acceptance rule; its traces charge the full "
        "independent correction and the judge's two submitted orientations on each disagreement. Judge logits are "
        "physically measured. Accuracy and complete adaptive ledgers are grouped replays. Hindsight uses labels.")
    target=judge/"AUDIT.json"
    scratch=target.with_suffix(".next")
    scratch.write_text(json.dumps(partial,indent=2)+"\n")
    scratch.replace(target)
    print("Verified",len(seen),"paired states in",len(e["batches"]),"batches.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
