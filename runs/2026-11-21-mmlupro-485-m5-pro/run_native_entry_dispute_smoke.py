"""Freeze the MMLU dispute model and physically run one paired ARC development batch."""
from collections import Counter
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fit_matched_native_rotation import bias_for
from learn_native_entry_disputes import pair
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from probe_rotated_short_options import block_logits
from run_native_end_gate import collect
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer


def freeze(root,folder):
    m=read(folder/"MATCHED_NATIVE_TRANSFER.json");e=read(folder/"ENTRY_GATE.json")
    entries={}
    for f,h in e["training_receipts"].items():entries.update(checked_batch(folder/f,h)["rows"])
    bank={p["id"]:p for name in PANELS for p in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
    rows=[]
    for f,h in m["receipts"].items():
        if not f.startswith("source-"):continue
        for r in checked_batch(folder/"matched-prefixes"/f,h)["rows"]:
            p=bank[r["id"]];labels=[int(grade_answer(r"\boxed{"+v+"}",p["answer"],p["grader"]).correct) for v in options(p["question"])]
            rows.append(dict(id=p["id"],ro=r["readout"],length=r["length"],draws=entries[p["id"]],target=labels))
    bias=bias_for(rows);source=[pair(r,bias,"native") for r in rows]
    sel=[r for r in source if r["first"]!=r["entry"] and r["target"][r["first"]]!=r["target"][r["entry"]]]
    ids=np.unique([r["id"] for r in rows]);x=np.stack([r["x"] for r in sel]);y=np.array([r["target"][r["entry"]] for r in sel])
    heads=[]
    for j in range(5):
        counts=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True))
        w=np.array([counts[r["id"]]/2 for r in sel]);assert len(set(y[w>0]))==2
        scale=StandardScaler().fit(x,sample_weight=w)
        model=LogisticRegression(C=.1,max_iter=300).fit(scale.transform(x),y,sample_weight=w)
        heads.append(dict(mean=scale.mean_.tolist(),scale=scale.scale_.tolist(),coef=model.coef_[0].tolist(),bias=float(model.intercept_[0])))
    return dict(position_bias=bias.tolist(),heads=heads,training_ids=ids.tolist(),informative=len(sel),
                native_threshold=read(root/"native-thinking-end-development"/"CALIBRATION.json")["threshold"],
                native_weight=1.,entry_weight=.25,adopt_threshold=.5,
                rule="Use entry when its first choice differs from native and mean dispute probability exceeds 0.5; otherwise use standardized native plus 0.25 times the two-position entry score.")


def decide(model,numeric,ds):
    r=pair(dict(ro=numeric["readout"],length=numeric["length"],draws=ds),np.array(model["position_bias"]),"native")
    probs=[expit(((r["x"]-h["mean"])/h["scale"])@h["coef"]+h["bias"]) for h in model["heads"]]
    p=float(np.mean(probs))
    return int(r["entry"] if r["entry"]!=r["first"] and p>model["adopt_threshold"] else r["fused"]),p


def entry_two(backend,question):
    vals=options(question);cases=[]
    for offset in (0,1):
        order=[(j+offset)%4 for j in range(4)]
        menu="\n".join(f"{letter}. {vals[i]}" for letter,i in zip("ABCD",order,strict=True))
        txt=stem(question)+"\n\nSelect the correct answer. Respond with its letter only.\n"+menu
        ids=[backend.encode(" "+c) for c in "ABCD"];assert all(len(x)==1 for x in ids)
        cases.append((backend.prepare_control(txt)+backend.encode("Answer:"),[x[0] for x in ids],order))
    scores=block_logits(backend,cases)
    return [dict(order=order,logits=x.tolist(),submitted=len(prompt),generated=1,
                 choice=order[int(x.argmax())],selected_token=ids[int(x.argmax())])
            for (prompt,ids,order),x in zip(cases,scores,strict=True)]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    f=root/"short-option-rotation-development";dest=f/"live-smoke";dest.mkdir(exist_ok=True)
    checkpoint=dest/"MODEL.json";model=freeze(root,f)
    if checkpoint.exists():assert read(checkpoint)==model
    else:atomic(checkpoint,model)
    qmodel,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    study=root/"arc-author-train-numeric-development";ds=read(study/"AUDIT.json")["panels"]["ARC-Challenge"]
    bank,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(study/ds["file"])))
    assert hash_file(study/ds["file"])==ds["roster_sha256"]
    problems=bank[:8];ids=[p.id for p in problems];assert set(ids).isdisjoint(model["training_ids"])
    ref=read(f/"NATIVE_ENTRY_DISPUTES.json")["fusion_alternatives"]["native_override_on_fused"]["ARC"]["choices"]
    priorroot=root/"native-thinking-end-development";na=read(priorroot/"AUDIT.json");oa=read(f/"AUDIT.json")
    base=root/"arc-short-vote-development";ba=read(base/"AUDIT.json")
    genfile=Path(collect.__code__.co_filename)
    assert hash_file(genfile)==read(priorroot/"REGISTRATION.json")["runner_sha256"]
    seal=dict(model_hash=hash_file(checkpoint),model_files=binding["files"],q=qmodel.sha256,ids=ids,seeds=[103303,103307],
              runner=hash_file(Path(__file__)),native_source=hash_file(genfile),target_receipt=hash_file(f/"NATIVE_ENTRY_DISPUTES.json"),
              scope="First eight registered ARC-Challenge development questions, both seeds, initialized model. Run native prefix and numeric readout and exactly two separate logical entry prompts batched per question, frozen decision and output; time measured over this complete route. Compare recorded Original70 in the same question batches from a previous session.")
    reg=dest/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=hash_file(reg);summaries={};receipts={};backend=None
    for seed in seal["seeds"]:
        name=f"ARC-Challenge-000-{seed}.json";path=dest/name
        native=checked_batch(priorroot/"batches"/name,na["receipts"][name])
        prev=checked_batch(f/name,oa["receipts"][name])
        control=checked_batch(base/"batches"/name,ba["receipts"][name])["arms"]["original70"]
        if not path.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter();batch=collect(backend,v60.short,[(p,seed) for p in problems],model["native_threshold"]);rows=[]
            for p,n in zip(problems,batch["rows"],strict=True):
                ds=entry_two(backend,p.question);chosen,prob=decide(model,n,ds)
                value=options(p.question)[chosen]
                rows.append(dict(id=p.id,seed=seed,native=n,entry=ds,chosen=chosen,probability=prob,value=value,
                                 gen=n["gen"]+2,total=n["gen"]+n["sub"]+sum(d["submitted"]+1 for d in ds)))
            seconds=perf_counter()-start
            atomic(path,dict(registration=digest,rows=rows,seconds=seconds))
        actual=read(path);assert actual["registration"]==digest
        s=Counter()
        for p,r,n,pr,c in zip(problems,actual["rows"],native["rows"],prev["rows"],control["rows"],strict=True):
            assert p.id==r["id"]==n["id"]==pr["id"]==c["problem_id"]
            i,prob=decide(model,n,pr["readouts"]["entry"]);target=ref[f"{p.id}/{seed}"]
            assert i==target[0] and abs(prob-target[1])<1e-7
            j,problive=decide(model,r["native"],r["entry"])
            assert r["chosen"]==j and abs(r["probability"]-problive)<1e-7
            assert r["gen"]==r["native"]["length"]+r["native"]["readout"]["generated"]+2
            assert r["total"]==r["gen"]+r["native"]["sub"]+sum(d["submitted"] for d in r["entry"])
            h=int(grade_answer(r"\boxed{"+r["value"]+"}",p.answer,p.grader).correct)
            s.update(n=1,correct=h,gen=r["gen"],total=r["total"],original=int(c["correct"]),original_gen=c["output_tokens"],
                     original_total=c["output_tokens"]+c["input_tokens_submitted"],matches_replay=int(i==j),
                     native_tokens_match=int(r["native"]["state"]["reasoning"]==n["state"]["reasoning"]))
        s.update(seconds=actual["seconds"],original_seconds=control["seconds"]);summaries[seed]=s;receipts[name]=hash_file(path)
        print(seed,s,flush=True)
    atomic(dest/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,stats=summaries,
        scope="Physical development smoke only. Historical Original70 wall times from another session and device load. End-to-end candidate time excludes loading the model, post-hoc auditing and file writes."))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development"/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
