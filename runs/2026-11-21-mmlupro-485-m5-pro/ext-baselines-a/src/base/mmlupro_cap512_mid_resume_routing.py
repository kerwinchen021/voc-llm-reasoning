"""Test the newly measured intermediate continuation limit in the frozen-model route."""

import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mmlupro_cap512_continuation import account
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_long_quota import physical_batches, selector_for
from mmlupro_cap512_mid_resume import ARMS, LIMIT, NAME as MID
from mmlupro_cap512_planning_margin import NAME as CONTROL
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW, load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES, add_categories, separate_risks
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
import portable_voc
from voc_baseline.grading import grade_answer


NAME = "mmlupro-cap512-mid-resume-routing-development"
NUMERIC_CUE = "\n\nSelect the numerical choice justified by the calculation. Final answer: " + r"\boxed{"


def audit_attempt(trial, question, tokenizer):
    token_count = trial["generated"]
    assert 0<token_count<=LIMIT
    offered = options(question["question"])
    if trial["complete"]:
        assert "readout" not in trial
        verdict = trial
    else:
        verdict = trial["readout"]
        widths = {v:len(tokenizer.encode(v+"}",add_special_tokens=False).ids) for v in offered}
        assert verdict["generated"]==widths[verdict["choice"]]
        cue_length = len(tokenizer.encode(NUMERIC_CUE,add_special_tokens=False).ids)
        prefill = trial["submitted"]+token_count-int(trial["finish"]=="eos")+cue_length
        assert verdict["submitted"]==prefill+len(widths)*(max(widths.values())-1)
    assert verdict["choice"] in offered
    answer = r"\boxed{"+verdict["choice"]+"}"
    assert verdict["correct"]==grade_answer(answer,question["answer"],question["grader"]).correct


def append_mid(root, keys, labels, ledger, allowed):
    folder = root/MID
    audit = read(folder/"AUDIT.json")
    status = read(folder/"manifest.json")
    assert (status["status"],status["states"],status["attempts"],status["errors"])==("complete",954,151,0)
    assert status["registration"]==audit["registration"] and len(audit["batches"])==120
    assert audit["registration"]["limit"]==LIMIT
    assert all(portable_voc.hash_file(root/p)==digest for p,digest in audit["registration"]["sources"].items())
    _,questions,_,batches = controls(root,"477")
    tokenizer_file = portable_voc.MODEL.with_name("tokenizer.json")
    assert portable_voc.hash_file(tokenizer_file)==audit["registration"]["tokenizer"]
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    index = {key:i for i,key in enumerate(keys)}
    records = np.repeat(ledger[:,:1],len(ARMS),axis=1)
    verified,seen = np.zeros(len(keys),dtype=bool),set()
    for name,ids,seed,_,base,_ in batches:
        receipt = checked_batch(folder/"batches"/name,audit["batches"][name])
        assert (receipt["ids"],receipt["seed"])==(ids,seed)
        costs = reconcile(base,tokenizer)
        for qid,trial,row,cost in zip(ids,receipt["rows"],base["rows"],costs,strict=True):
            key = (qid,seed)
            assert key not in seen and key==(row["id"],row["seed"])
            seen.add(key)
            i = index[key]
            assert tuple(ledger[i,0])==cost and (trial is not None)==bool(allowed[i,1])
            if trial is None:
                continue
            audit_attempt(trial,questions[qid],tokenizer)
            records[i] = account(row,trial,cost[2])
            verified[i] = True
    assert seen==set(keys) and verified.sum()==151 and np.array_equal(verified,allowed[:,1])
    n = len(labels)
    new_labels = (*labels,*(action.replace("mid_","long_",1) for action in ARMS))
    assert len(set(new_labels))==len(new_labels)
    return (new_labels,np.column_stack((ledger[:,:n],records,ledger[:,n:])),
            np.column_stack((allowed[:,:n],np.repeat(verified[:,None],len(ARMS),axis=1),allowed[:,n:])))


def run(root):
    raw = root/RAW
    captured = read(raw/"ACQUISITION.json")
    sources,batch_count,keys,old_labels,values,_ = load_raw_panel(root,captured)
    design,early,old_ledger,old_allowed,original,folds,seeds = values
    topic = REG.with_name("cohort477.jsonl")
    x,_ = add_categories(early,keys,topic)
    late,_ = add_categories(design,keys,topic)
    groups = physical_batches(root,captured["batches"],keys,folds)
    labels,ledger,allowed = append_mid(root,keys,old_labels,old_ledger,old_allowed)
    control = root/CONTROL/"AUDIT.json"
    for path in (control,root/MID/"AUDIT.json"):
        sources[str(path.relative_to(root))] = portable_voc.hash_file(path)
    reference = read(control)["results"]
    cases = (
        ("reference_224",old_labels,old_ledger,old_allowed,224,50,None),
        ("reference_512",old_labels,old_ledger,old_allowed,512,50,None),
        ("up_to_320",labels,ledger,allowed,320,50,None),
        ("up_to_320_with_margin",labels,ledger,allowed,320,48,None),
        ("up_to_320_one_long_per_batch",labels,ledger,allowed,320,50,1),
        ("all_limits",labels,ledger,allowed,512,50,None),
        ("all_limits_one_long_per_batch",labels,ledger,allowed,512,50,1),
    )
    results = {}
    for name,moves,records,legal,cap,plan,quota in cases:
        eligibility = legal.copy()
        long_actions = np.zeros(len(moves),dtype=bool)
        for i,action in enumerate(moves[1:],1):
            ceiling = int(action.rsplit("_",1)[-1])
            if ceiling>cap:
                eligibility[:,i] = False
            long_actions[i] = ceiling>224
        trace = {}
        result = evaluate(design,x,records,eligibility,original,folds,seeds,None,
            continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(records,moves),
            restart_panel=(late,records,eligibility),restart_predictor=separate_risks(records[:,0,0],True),
            restart_penalties=PENALTIES,actions=(*moves,*INDEPENDENT),continuation_labels=moves,
            planning_generation_pct=plan,replay_trace=trace,
            continuation_selector=None if quota is None else selector_for(groups,long_actions,quota))
        counts = np.bincount(groups[long_actions[trace["continuation"]]],minlength=batch_count)
        assert quota is None or counts.max()<=quota
        results[name] = dict(cap=cap,calibration_original70_pct=plan,
                             batch_long_limit=quota,selected_long=int(counts.sum()),result=result)
    for case,baseline in (("reference_224","up_to_224"),("reference_512","frozen_development_reference")):
        assert json.loads(json.dumps(results[case]["result"]))==reference[baseline]["result"]
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    staged = folder/"AUDIT.next"
    staged.write_text(json.dumps(dict(states=len(keys),batches=batch_count,results=results,sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),
        evaluator=portable_voc.hash_file(Path(evaluate.__code__.co_filename)),
        scope="Exposed 477 development questions. Prior 224 and 512 limits are reproduced on the same "
        "folds. Continuation eligibility and quota use the observed capped draft and real batch boundaries. "
        "Measured action costs include repeated input and all generated tokens. This is replay, with no "
        "new end-to-end timing or independent evaluation."),indent=2)+"\n")
    staged.replace(folder/"AUDIT.json")
    for name,entry in results.items():
        print(name,entry["selected_long"],{seed:(v["correct"],round(v["generated_saving_pct"],3),
            round(v["total_saving_pct"],3)) for seed,v in entry["result"]["residual_correction"].items()})


if __name__=="__main__":
    run(Path(sys.argv[1]))
