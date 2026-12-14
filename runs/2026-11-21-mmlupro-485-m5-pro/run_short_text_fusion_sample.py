"""Physically check the calibrated cheap route, with equal-weight answers as a paired diagnostic."""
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
from mmlupro_blind_fusion_live import native_fusion,scorer_for,short_solve
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_prompt_native_live import OPTIONS, choose_entry,near
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_native_entry_dispute_smoke import entry_two
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    folder=root/"short-option-rotation-development/mmlu-transfer";out=folder/"short-text-live";out.mkdir(exist_ok=True)
    prior=read(folder/"fusion-live/REGISTRATION.json")
    source=folder/"SHORT_TEXT_CALIBRATION.json";model=read(source);weights=np.array(model["weights"])
    q,plan,_,entry,binding=inputs(root,portable_voc.MODEL.parent)
    assert binding["files"]==prior["model"] and q.sha256==prior["q"]
    seal=dict(source=hash_file(source),runner=hash_file(Path(__file__)),matched_full_sample=hash_file(folder/"fusion-live/AUDIT.json"),
        model=binding["files"],batches=prior["batches"],chosen=model["chosen"],weights=weights.tolist(),
        scope="Same first development batch in each roster and seed. Every chosen branch recomputed in original order. Policy selection, all calls, aggregation and diagnostic equal-weight argmax are timed; model loading is excluded as in matched runs.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    src=root/"mmlupro-prompt-batch-independent-fresh";score=load_score_module(src/read(src/"REGISTRATION.json")["scorer"])
    rule=BlindFusion(read(root/"mmlu-author-dev-blind-fusion-replication/REGISTRATION.json"));backend=None
    summary={};receipts={}
    for panel,dirname in zip(("old","fresh"),PANELS):
        d=root/dirname;qs={r["id"]:r for r in map(json.loads,(d/"cohort.jsonl").read_text().splitlines())}
        for n,h in prior["batches"][panel].items():
            b=checked_batch(d/"metal/batches"/n,h);seed=b["seed"];keys=b["ids"];ctrl=b["arms"]["original70"]
            file=out/(panel+"-"+n)
            if not file.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                start=perf_counter();pred={};bills={}
                assigned=choose_entry([qs[k] for k in keys],entry["entry_categories"],entry["folds"]["0"]["entry"])
                for action in OPTIONS:
                    ids=[k for k,a in zip(keys,assigned) if a==action]
                    if not ids:continue
                    pairs=[(Problem(k,qs[k]["question"],qs[k]["answer"],qs[k]["grader"]),seed) for k in ids]
                    if action!="blind_112":
                        assert action!="blind_224"
                        block=(native_fusion(backend,q,v60,plan,score,pairs,rule) if action=="native_512" else
                               near(backend,q,v60,plan,score,pairs,int(action.rsplit("_",1)[1])))
                        bills[action]=[block["generated"],block["submitted"]]
                        for r in block["rows"]:pred[r["id"]]=dict(action=action,answer=r["answer"],equal=r["answer"])
                        continue
                    short=short_solve(backend,scorer_for(backend),v60.short,pairs);gg=ss=0
                    for k,s in zip(ids,short,strict=True):
                        question=qs[k]["question"];entry_scores=entry_two(backend,question);frag=capture(backend,question)["draws"]
                        direct=s["scores"] is None
                        score0=np.eye(4)[s["choice"]] if direct else centered(s["scores"])
                        signals=np.column_stack([score0,aligned(entry_scores),aligned(frag)])
                        w=weights if len(weights)==3 else weights[:3] if direct else weights[3:]
                        i=int((signals@w).argmax());eq=int(signals.sum(axis=1).argmax());vals=options(question)
                        emit=len(backend.encode(vals[i]+"}"))
                        g=s["draft_generated"]+s["generated"]+4+emit
                        sub=s["draft_submitted"]+s["submitted"]+sum(x["submitted"] for x in entry_scores+frag)
                        gg+=g;ss+=sub
                        pred[k]=dict(action=action,answer=r"\boxed{"+vals[i]+"}",equal=r"\boxed{"+vals[eq]+"}",
                            short=s,entry=entry_scores,excerpt=frag,generated=g,submitted=sub,choice=i,equal_choice=eq)
                    bills[action]=[gg,ss]
                assert set(pred)==set(keys)
                atomic(file,dict(registration=hash_file(reg),source=h,rows=pred,bills=bills,seconds=perf_counter()-start))
            record=read(file);assert record["registration"]==hash_file(reg) and record["source"]==h
            base=b["arms"].get("fusion112") or b["arms"]["direct_box_fallback"]["base"];nmatch=ematch=correct=equal=0
            for r in base["rows"]:
                k=r["id"];p=qs[k];rr=record["rows"][k]
                if rr["action"]=="blind_112":
                    key=f"{k}/{seed}";nmatch+=int(rr["choice"]==model["result"]["choices"][key]);ematch+=int(rr["equal_choice"]==model["equal"]["choices"][key])
                else:
                    assert r["entry_action"]==rr["action"]
                    nmatch+=int(rr["answer"]==r["answer"]);ematch+=int(rr["equal"]==r["answer"])
                correct+=int(grade_answer(rr["answer"],p["answer"],p["grader"]).correct)
                equal+=int(grade_answer(rr["equal"],p["answer"],p["grader"]).correct)
            g,sub=map(int,np.sum(list(record["bills"].values()),axis=0))
            summary[f"{panel}/{seed}"]=dict(n=len(keys),correct=correct,equal_correct=equal,generated=g,total=g+sub,seconds=record["seconds"],
                original=sum(int(r["correct"]) for r in ctrl["rows"]),original_gen=ctrl["generated"],original_total=ctrl["generated"]+ctrl["submitted"],
                original_seconds=ctrl["seconds"],matches=nmatch,equal_matches=ematch)
            receipts[file.name]=hash_file(file);print(panel,seed,summary[f"{panel}/{seed}"],flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,registration=hash_file(reg),receipts=receipts,by_seed=summary))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
