"""Execute complete frozen fusion on the first paired development batch of each cohort."""
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys

import numpy as np
import portable_voc
from combine_native_rotation_evidence import centered
from fuse_short_entry_answers import aligned
from mathbench_choice_readout import load_score_module
from measure_retrieved_passage_choices import capture
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_fusion_live import native_fusion, scorer_for, short_solve
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_prompt_native_live import OPTIONS, choose_entry, near
from mmlupro_route_confirmation import REG, options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_native_end_gate import collect
from run_native_entry_dispute_smoke import entry_two
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def execute(b,q,v60,plan,weights,rule,scorer,subjects,seed,threshold):
    start=perf_counter()
    assigned=choose_entry(subjects,weights["entry_categories"],weights["folds"]["0"]["entry"])
    bank={r["id"]:Problem(r["id"],r["question"],r["answer"],r["grader"]) for r in subjects}
    rows={};bills={}
    for act in OPTIONS:
        keys=[r["id"] for r,a in zip(subjects,assigned,strict=True) if a==act]
        if not keys:continue
        pairs=[(bank[k],seed) for k in keys]
        if act!="blind_112":
            assert act!="blind_224"
            if act=="native_512":block=native_fusion(b,q,v60,plan,scorer,pairs,rule)
            else:block=near(b,q,v60,plan,scorer,pairs,int(act.rsplit("_",1)[1]))
            bills[act]=dict(generated=block["generated"],submitted=block["submitted"])
            for r in block["rows"]:rows[r["id"]]=dict(answer=r["answer"],action=act)
            continue
        short=short_solve(b,scorer_for(b),v60.short,pairs)
        native=collect(b,v60.short,pairs,threshold)["rows"]
        gen=sub=0
        for k,d,n in zip(keys,short,native,strict=True):
            problem=bank[k];entry=entry_two(b,problem.question);retrieved=capture(b,problem.question)["draws"]
            evidence=np.eye(4)[d["choice"]] if d["scores"] is None else centered(d["scores"])
            chosen=int((evidence+centered(n["readout"]["scores"])+aligned(entry)+aligned(retrieved)).argmax())
            value=options(problem.question)[chosen];emit=len(b.encode(value+"}"))
            g=d["draft_generated"]+d["generated"]+n["gen"]+sum(x["generated"] for x in entry+retrieved)+emit
            t=d["draft_submitted"]+d["submitted"]+n["sub"]+sum(x["submitted"] for x in entry+retrieved)
            rows[k]=dict(action=act,choice=chosen,answer=r"\boxed{"+value+"}",short=d,native=n,entry=entry,retrieved=retrieved,
                         generated=g,submitted=t,emit=emit);gen+=g;sub+=t
        bills[act]=dict(generated=gen,submitted=sub)
    assert set(rows)==set(bank)
    return dict(rows=rows,bills=bills,seconds=perf_counter()-start)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    f=root/"short-option-rotation-development";parent=f/"mmlu-transfer";out=parent/"fusion-live";out.mkdir(exist_ok=True)
    proof=read(parent/"PAID_SHORT_FUSION.json");assert proof["chosen"]=="scores"
    replay=proof["outcomes"]["scores"]["choices"]
    q,plan,_,weights,binding=inputs(root,portable_voc.MODEL.parent)
    fitfile=root/"mmlu-author-dev-blind-fusion-replication/REGISTRATION.json";rule=BlindFusion(read(fitfile))
    native_file=f/"live-smoke/MODEL.json";threshold=read(native_file)["native_threshold"]
    score_root=root/"mmlupro-prompt-batch-independent-fresh";scorer=load_score_module(score_root/read(score_root/"REGISTRATION.json")["scorer"])
    selected={}
    for key,blocks in read(parent/"REGISTRATION.json")["batches"].items():
        first=sorted(blocks)[0].split("-")[0]
        selected[key]={n:h for n,h in blocks.items() if n.startswith(first+"-")}
        assert len(selected[key])==2
    reg=out/"REGISTRATION.json";seal=dict(runner=hash_file(Path(__file__)),decision=hash_file(parent/"PAID_SHORT_FUSION.json"),
        native=hash_file(native_file),fusion=hash_file(fitfile),model=binding["files"],q=q.sha256,
        calls={fun.__name__:hash_file(Path(fun.__code__.co_filename)) for fun in (short_solve,collect,entry_two,capture,near,native_fusion,choose_entry)},
        batches=selected,scope="First paired eight-question development batch in each complementary roster, same order as historical reference. Physically recompute every chosen component on actual route subgroups; compare to earlier matched Original70 wall. No formal panel.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    backend=None;data={};receipts={}
    for panel,src in zip(("old","fresh"),PANELS,strict=True):
        folder=root/src;qs={q["id"]:q for q in map(json.loads,(folder/"cohort.jsonl").read_text().splitlines())}
        for name,h in selected[panel].items():
            ref=checked_batch(folder/"metal/batches"/name,h);s=ref["seed"];ctrl=ref["arms"]["original70"]
            base=ref["arms"].get("fusion112") or ref["arms"]["direct_box_fallback"]["base"]
            file=out/(panel+"-"+name)
            if not file.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                actual=execute(backend,q,v60,plan,weights,rule,scorer,[qs[k] for k in ref["ids"]],s,threshold)
                atomic(file,dict(registration=hash_file(reg),source=h,**actual))
            d=read(file);assert d["registration"]==hash_file(reg) and d["source"]==h
            matches=correct=short_n=0;differences=[]
            for r in base["rows"]:
                k=r["id"];p=qs[k];row=d["rows"][k];assert r["entry_action"]==row["action"]
                answer=row["answer"];correct+=int(grade_answer(answer,p["answer"],p["grader"]).correct)
                expected=r["answer"]
                if row["action"]=="blind_112":
                    short_n+=1;idx=replay[f"{k}/{s}"];expected=r"\boxed{"+options(p["question"])[idx]+"}"
                matches+=int(expected==answer)
                if expected!=answer:differences.append(k)
            gen=sum(x["generated"] for x in d["bills"].values());sub=sum(x["submitted"] for x in d["bills"].values())
            data[f"{panel}/{s}"]=dict(n=len(ref["ids"]),short_n=short_n,correct=correct,gen=gen,total=gen+sub,seconds=d["seconds"],
                original=sum(r["correct"] for r in ctrl["rows"]),original_gen=ctrl["generated"],original_total=ctrl["generated"]+ctrl["submitted"],
                original_seconds=ctrl["seconds"],replay_answer_matches=matches,differences=differences)
            receipts[file.name]=hash_file(file);print(panel,name,data[f"{panel}/{s}"],flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,registration=hash_file(reg),by_seed=data,receipts=receipts))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
