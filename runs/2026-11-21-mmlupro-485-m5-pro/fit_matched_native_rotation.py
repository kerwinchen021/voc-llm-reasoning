"""Fit conditional letter-score purchases on length-matched native development prefixes."""
from collections import Counter,defaultdict
from dataclasses import replace
import fcntl
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from audit_original_replacement import original_rows
from calibrate_native_end_gap import gaps_for, MINIMUM
from combine_native_rotation_evidence import centered,evidence
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_controller.state import State


def reconstruct(b,short,control,gaps,threshold):
    old=State.from_dict(control["original_state"])
    assert len(old.reasoning)==gaps["n"] and len(gaps["gaps"])==gaps["n"]-MINIMUM
    step=next((MINIMUM+i for i,x in enumerate(gaps["gaps"]) if x<=threshold),None)
    ids=old.reasoning if step is None else tuple(old.reasoning[:step])+(b.think_end,)
    reason="think_end" if ids[-1]==b.think_end else old.finish_reason
    st=replace(old,reasoning=tuple(ids),text=b.tokenizer.decode(list(ids),skip_special_tokens=True),finish_reason=reason)
    prefix=short.complete_state_input(b,st)+b.encode("\n\nFinal answer: "+r"\boxed{")
    vals=options(st.question)
    ro=readout(b,scorer_for(b),prefix,[b.encode(v+"}") for v in vals],vals)
    return dict(readout=ro,gen=len(ids)+ro["generated"],sub=len(st.prompt)+ro["submitted"],length=len(ids)),ids


def acquire(root,folder,controls,rosters):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    qmodel,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    source=root/"native-thinking-end-development";cal=read(source/"CALIBRATION.json");base=read(source/"AUDIT.json")
    rot=read(folder/"ENTRY_GATE.json");reg0=checked_batch(folder/"TRAIN_REGISTRATION.json",rot["registration"])
    assert reg0["model"]==cal["model"]==binding["files"] and reg0["q"]==qmodel.sha256
    seal=dict(runner=hash_file(Path(__file__)),native=hash_file(source/"AUDIT.json"),cal=hash_file(source/"CALIBRATION.json"),
              entry=hash_file(folder/"ENTRY_GATE.json"),ids=reg0["ids"],threshold=cal["threshold"],
              rule="Replay threshold on recorded original tokens. Score numeric choices on reconstructed native prefixes. Fit pooled weight and optionally purchase positional answer evidence only below a native margin, using MMLU only. Test ARC with previously physically executed native trajectories.")
    reg=folder/"MATCHED_REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=hash_file(reg);b=None;receipts={};rows={};seconds=0.
    packed=folder/"matched-prefixes";packed.mkdir(exist_ok=True)
    groups=[("source",i,[(k,s) for k in seal["ids"][i:i+8] for s in (103303,103307)]) for i in range(0,len(seal["ids"]),8)]
    checks={}
    for name,h in sorted(base["receipts"].items()):
        if "ARC-Challenge-000" not in name:continue
        for raw in checked_batch(source/"batches"/name,h)["rows"]:
            checks[raw["id"],raw["seed"]]=raw
    groups.append(("check",0,list(checks)))
    for group,i,keys in groups:
        path=packed/f"{group}-{i:03}.json"
        if not path.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            clock=perf_counter();records=[]
            for k,s in keys:
                control=controls[k,s]
                previous=cal["cases"].get(f"{k}/{s}")
                gaps=previous if previous is not None else gaps_for(b,control)
                r,ids=reconstruct(b,v60.short,control,gaps,cal["threshold"])
                if group=="check":
                    raw=checks[k,s];ro=raw["readout"]
                    match=list(ids)==raw["state"]["reasoning"]
                    r.update(prefix_equal=match,choice_equal=ro["choice"]==r["readout"]["choice"],
                             max_score_diff=float(np.max(np.abs(np.array(ro["scores"])-r["readout"]["scores"]))))
                    if match:assert r["gen"]==raw["gen"] and r["sub"]==raw["sub"] and r["max_score_diff"]<.15
                records.append(dict(id=k,seed=s,**r))
            atomic(path,dict(registration=digest,rows=records,seconds=perf_counter()-clock))
        record=read(path);assert record["registration"]==digest and keys==[(r["id"],r["seed"]) for r in record["rows"]]
        receipts[path.name]=hash_file(path);seconds+=record["seconds"]
        if group=="source":rows.update(((r["id"],r["seed"]),r) for r in record["rows"])
        else:checks=record["rows"]
    assert len(rows)==192 and len(checks)==16
    return rows,receipts,dict(n=len(checks),prefix_matches=sum(x["prefix_equal"] for x in checks),
        choices_match=sum(x["choice_equal"] for x in checks)),seconds


def observation(p,n,c,draws,panel):
    vals=options(p["question"]);ro=n["readout"]
    labels=np.array([int(grade_answer(r"\boxed{"+v+"}",p["answer"],p["grader"]).correct) for v in vals])
    assert labels.any()
    return dict(id=p["id"],seed=c["seed"],panel=panel,draws=draws,nums=centered(ro["scores"]),
        margin=ro["margin"],labels=labels,native_hit=int(labels[ro["choice"]]),gen=n["gen"],total=n["gen"]+n["sub"],
        control=int(c["correct"]),cg=c["output_tokens"],ct=c["output_tokens"]+c["input_tokens_submitted"])


def cached(rows,bias):
    return [dict(r,entry={n:(evidence(r["draws"][:n],bias),n,sum(d["submitted"]+d["generated"] for d in r["draws"][:n])) for n in (1,2,4)}) for r in rows]


def bias_for(rows):
    unique={r["id"]:r["draws"] for r in rows}
    x=np.array([[d["logits"] for d in draws] for draws in unique.values()])
    return (x-x.mean(axis=2,keepdims=True)).mean(axis=(0,1))


def stats(rows,cfg):
    n,w,margin=cfg;out=defaultdict(Counter)
    for r in rows:
        use=w>0 and (margin is None or r["margin"]<=margin)
        z,g,t=r["entry"][n]
        h=int(r["labels"][int(np.argmax(r["nums"]+w*z))]) if use else r["native_hit"]
        s=out[f'{r["panel"]}/{r["seed"]}']
        s.update(n=1,correct=h,native=r["native_hit"],original=r["control"],
            original_gen=r["cg"],original_total=r["ct"],gen=r["gen"]+g*use,total=r["total"]+t*use,
            purchase=int(use),fixed=int(h>r["native_hit"]),spoiled=int(h<r["native_hit"]))
    return out


def optimize(rows):
    def rank(cfg):
        ss=stats(rows,cfg).values()
        return (-max(max(0.,2*s["gen"]/s["original_gen"]-1) for s in ss),
                min((s["correct"]-s["original"])/s["n"] for s in ss),sum(s["correct"] for s in ss),-sum(s["total"] for s in ss))
    configs=[(1,0.,None),*product((1,2,4),(.125,.25,.5,1.,2.),(.25,.5,1.,2.,None))]
    return max(configs,key=rank)


def run(root):
    folder=root/"short-option-rotation-development"
    controls,_=original_rows(root)
    rosters={}
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        for p in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()):
            rosters[p["id"]]=(p,panel)
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows,receipts,verify,seconds=acquire(root,folder,controls,rosters)
    ea=read(folder/"ENTRY_GATE.json");entries={}
    for f,h in ea["training_receipts"].items():entries.update(checked_batch(folder/f,h)["rows"])
    source=[observation(rosters[k][0],r,controls[k,s],entries[k],rosters[k][1]) for (k,s),r in rows.items()]
    native=root/"native-thinking-end-development";na=read(native/"AUDIT.json");ra=read(folder/"AUDIT.json");held=[]
    dataset=root/"arc-author-train-numeric-development"
    panel=read(dataset/"AUDIT.json")["panels"]["ARC-Challenge"]
    bank={p["id"]:p for p in map(json.loads,(dataset/panel["file"]).read_text().splitlines())}
    for f,h in ra["receipts"].items():
        batch=checked_batch(folder/f,h);nb=checked_batch(native/"batches"/f,na["receipts"][f])
        for a,b in zip(batch["rows"],nb["rows"],strict=True):
            k,s=a["id"],a["seed"];assert (k,s)==(b["id"],b["seed"]) and k not in entries
            r=observation(bank[k],b,controls[k,s],a["readouts"]["entry"],"ARC-Challenge");assert r["native_hit"]==b["correct"];held.append(r)
    cross={}
    for panel in ("old","fresh"):
        src=[r for r in source if r["panel"]!=panel];val=[r for r in source if r["panel"]==panel]
        bias=bias_for(src);cfg=optimize(cached(src,bias))
        cross[panel]=dict(config=cfg,scores=stats(cached(val,bias),cfg))
    bias=bias_for(source);cfg=optimize(cached(source,bias));result=stats(cached(held,bias),cfg)
    atomic(folder/"MATCHED_NATIVE_TRANSFER.json",dict(independent=False,registration=hash_file(folder/"MATCHED_REGISTRATION.json"),
        receipts=receipts,old_arc_physical_check=verify,measured_component_seconds=seconds,source_crossfit=cross,config=cfg,
        source=stats(cached(source,bias),cfg),arc=result,wall_seconds=None,
        scope="96 MMLU questions with both seeds. Reconstruct teacher-forced early-stop prefixes from archived control tokens, measure real numeric suffix scores. Replay need not reproduce online sampled tokens. ARC evaluation uses the original physical gate outputs. Purchase optional debiased entry logits only if the already paid native numeric margin qualifies. Training-group question-only bias and separate whole-group transfer checks. All actual source readout times are component times."))
    print(verify,cfg,result)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
