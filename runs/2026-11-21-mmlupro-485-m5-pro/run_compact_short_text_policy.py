"""Execute frozen short-answer calibration with packed prefill and exact zero-weight pruning."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys

import numpy as np
import portable_voc
from combine_native_rotation_evidence import centered
from mathbench_choice_readout import load_score_module
from measure_retrieved_passage_choices import display,retrieve
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_fusion_live import native_fusion,scorer_for,short_solve
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_prompt_native_live import OPTIONS,choose_entry,near,blind
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from probe_rotated_short_options import block_logits
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def prompts(b,text,fragment):
    values=options(text);assert len(values)==4
    if fragment:
        question,context,_=retrieve(text)
        lead=(f"Passage excerpts:\n{context}\n\n" if context else "")+"Question: "+question
        lead+="\n\nChoose the correct numerical answer. Reply with its letter.\n"
        values=[display(v) for v in values];offsets=(0,2)
    else:
        lead=stem(text)+"\n\nSelect the correct answer. Respond with its letter only.\n";offsets=(0,1)
    token_ids=[b.encode(" "+c) for c in "ABCD"];assert all(len(t)==1 for t in token_ids)
    for offset in offsets:
        order=[(j+offset)%4 for j in range(4)]
        menu="\n".join(f"{letter}. {values[i]}" for letter,i in zip("ABCD",order,strict=True))
        yield (b.prepare_control(lead+menu)+b.encode("Answer:"),[t[0] for t in token_ids],order)


def cheap(b,v60,pairs,weights):
    start=perf_counter();short=short_solve(b,scorer_for(b),v60.short,pairs);short_seconds=perf_counter()-start
    queries={};rows={};read_start=perf_counter();padded=0
    for (p,_),s in zip(pairs,short,strict=True):
        direct=s["scores"] is None;w=weights if len(weights)==3 else weights[:3] if direct else weights[3:]
        for j in (1,2):
            if w[j]!=0:
                for i,case in enumerate(prompts(b,p.question,j==2)):queries[p.id,j,i]=case
    ordered=sorted(queries,key=lambda key:len(queries[key][0]));draws={}
    for start in range(0,len(ordered),8):
        keys=ordered[start:start+8];cases=[queries[k] for k in keys]
        padded+=len(cases)*max(len(c[0]) for c in cases)
        for k,raw,case in zip(keys,block_logits(b,cases),cases,strict=True):
            draws[k]=dict(order=case[2],logits=raw.tolist(),submitted=len(case[0]),generated=1)
    totals=Counter()
    for (p,_),s in zip(pairs,short,strict=True):
        direct=s["scores"] is None;w=weights if len(weights)==3 else weights[:3] if direct else weights[3:]
        first=np.eye(4)[s["choice"]] if direct else centered(s["scores"])
        vals=options(p.question);scores=first*w[0];charged=[]
        for j in (1,2):
            if w[j]==0:continue
            ds=[draws[p.id,j,i] for i in range(2)]
            evidence=centered(sum(np.array(d["logits"])[np.argsort(d["order"])] for d in ds))
            scores+=w[j]*evidence;charged.extend(ds)
        i=int(scores.argmax());emit=len(b.encode(vals[i]+"}"))
        g=s["draft_generated"]+s["generated"]+len(charged)+emit
        sub=s["draft_submitted"]+s["submitted"]+sum(v["submitted"] for v in charged)
        rows[p.id]=dict(action="blind_112",answer=r"\boxed{"+vals[i]+"}",short=s,choice=i,reads=charged,emit=emit,gen=g,sub=sub)
        totals.update(gen=g,sub=sub,reads=len(charged),omitted=4-len(charged))
    return rows,dict(totals,padded_letter_input=padded,short_seconds=short_seconds,readout_and_decision_seconds=perf_counter()-read_start)


def evaluate(b,q,v60,plan,entry,weights,rule,scorer,qs,seed):
    t=perf_counter();routes=choose_entry(qs,entry["entry_categories"],entry["folds"]["0"]["entry"])
    rows={};ledger={}
    for action in OPTIONS:
        subset=[r for r,a in zip(qs,routes,strict=True) if a==action]
        if not subset:continue
        pairs=[(Problem(r["id"],r["question"],r["answer"],r["grader"]),seed) for r in subset];t0=perf_counter()
        if action=="blind_112":
            decisions,expense=cheap(b,v60,pairs,weights);rows.update(decisions)
        else:
            cap=int(action.rsplit("_",1)[1])
            if action=="native_512":data=native_fusion(b,q,v60,plan,scorer,pairs,rule)
            elif action.startswith("blind_"):data=blind(b,v60,scorer,pairs,cap)
            else:data=near(b,q,v60,plan,scorer,pairs,cap)
            for r in data["rows"]:rows[r["id"]]=dict(action=action,answer=r["answer"])
            expense=dict(gen=data["generated"],sub=data["submitted"],reads=0,omitted=0)
        ledger[action]=dict(expense,seconds=perf_counter()-t0,n=len(subset))
    assert set(rows)=={r["id"] for r in qs}
    return dict(rows=rows,ledger=ledger,seconds=perf_counter()-t)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder=root/"short-option-rotation-development/mmlu-transfer";out=folder/"compact-live";out.mkdir(exist_ok=True)
    src=folder/"SHORT_TEXT_CALIBRATION.json";model=read(src);weights=np.array(model["weights"]);plans={}
    q,plan,_,entry,binding=inputs(root,portable_voc.MODEL.parent)
    fusion=root/"mmlu-author-dev-blind-fusion-replication/REGISTRATION.json";rule=BlindFusion(read(fusion))
    score_root=root/"mmlupro-prompt-batch-independent-fresh";scorer=load_score_module(score_root/read(score_root/"REGISTRATION.json")["scorer"])
    ref=read(folder/"short-text-live/REGISTRATION.json");assert ref["model"]==binding["files"]
    for group,d in zip(("old","fresh"),PANELS):
        plans[group]=(root/d/"cohort.jsonl",root/d/"metal/batches",ref["batches"][group])
    arc=root/"arc-author-train-numeric-development";index=read(arc/"AUDIT.json");records=root/"arc-short-vote-development"
    archive=read(records/"AUDIT.json")["receipts"]
    for g in ("ARC-Challenge","ARC-Easy"):
        plans[g]=(arc/index["panels"][g]["file"],records/"batches",{n:h for n,h in archive.items() if n.startswith(g+"-")})
    seal=dict(runner=hash_file(Path(__file__)),model=binding["files"],revision=binding["revision"],q=q.sha256,fusion=hash_file(fusion),
        trained=hash_file(src),mmlu_reference=hash_file(folder/"short-text-live/AUDIT.json"),weights=model["weights"],
        plan={g:dict(roster=hash_file(r),files=files) for g,(r,_,files) in plans.items()},
        scope="All 23 ARC-Challenge and seven ARC-Easy exposed questions, double seeds. First paired MMLU batch on both development complements for comparison to the unpruned physical policy. Exact zero-weight inputs omitted; length-sorted prefill groups of up to eight per physical short subgroup. No label or target identity used for decisions. Timing excludes model load and grading. Historical matched Original70 timing is from an earlier session.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    results={};receipts={};backend=None;paired={}
    reference=read(folder/"short-text-live/AUDIT.json")
    for group,(ro,where,files) in plans.items():
        qs={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())}
        for n,h in sorted(files.items()):
            prior=checked_batch(where/n,h);c=prior["arms"]["original70"];seed=prior["seed"];ids=prior["ids"]
            name=group+"-"+n;file=out/name
            if not file.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                item=evaluate(backend,q,v60,plan,entry,weights,rule,scorer,[qs[k] for k in ids],seed)
                atomic(file,dict(registration=hash_file(reg),source=h,**item))
            raw=read(file);assert raw["registration"]==hash_file(reg) and raw["source"]==h
            s=results.setdefault(f"{group}/{seed}",Counter())
            for k,baseline in zip(ids,c["rows"],strict=True):
                assert baseline["problem_id"]==k
                rec=raw["rows"][k];hit=int(grade_answer(rec["answer"],qs[k]["answer"],qs[k]["grader"]).correct)
                ctrl=int(grade_answer((baseline["raw"].get("answer") or {}).get("text",""),qs[k]["answer"],qs[k]["grader"]).correct)
                assert ctrl==baseline["correct"]
                s.update(n=1,correct=hit,original=ctrl,fix=int(hit>ctrl),spoil=int(hit<ctrl))
                paired[f"{k}/{seed}"]=dict(group=group,hit=hit,original=ctrl,action=rec["action"])
            for v in raw["ledger"].values():s.update(generated=v["gen"],total=v["gen"]+v["sub"],letter_reads=v["reads"],omitted=v["omitted"])
            s.update(seconds=raw["seconds"],original_seconds=c["seconds"],original_gen=c["generated"],original_total=c["generated"]+c["submitted"])
            if not group.startswith("ARC"):
                old=checked_batch(folder/"short-text-live"/name,reference["receipts"][name])
                s.update(unpruned_matches=sum(old["rows"][k]["answer"]==raw["rows"][k]["answer"] for k in ids),unpruned_seconds=old["seconds"])
            receipts[name]=hash_file(file);print(group,n,s["correct"],s["n"],flush=True)
    for label,s in results.items():
        group,seed=label.split("/");ds=np.array([v["hit"]-v["original"] for k,v in paired.items() if k.endswith("/"+seed) and v["group"]==group])
        rng=np.random.default_rng(1021);s["paired_delta_95_pp"]=list(np.quantile(ds[rng.integers(len(ds),size=(10000,len(ds)))].mean(axis=1)*100,[.025,.975]))
    atomic(out/"AUDIT.json",dict(independent=False,registration=hash_file(reg),by_seed=results,paired=paired,receipts=receipts))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
