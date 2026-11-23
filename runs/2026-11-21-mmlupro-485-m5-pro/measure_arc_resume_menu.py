"""Measure the 64-token ARC development arm and audit attainable gains under shared choices."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc
from audit_resume_menu import optimize,SEEDS
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_deferred_native_final import run_batch
from run_resume16_transfer import panels
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,model=bind(root);out=word/"arc-resume-menu";out.mkdir(exist_ok=True)
    f=root/"short-option-rotation-development";p=f/"mmlu-transfer"
    short=read(p/"arc-all-short/AUDIT.json");early=read(f/"live-complete/AUDIT.json")
    short16=read(word/"resume16-live/AUDIT.json");cap_data=read(word/"resume64/AUDIT.json")
    reg=register(out/"REGISTRATION.json",dict(source=hash_file(word/"resume16-live/MENU.json"),runner=hash_file(Path(__file__)),
        policy=hash_file(Path(run_batch.__code__.co_filename)),early=hash_file(f/"live-complete/AUDIT.json"),
        short=hash_file(p/"arc-all-short/AUDIT.json"),q=q.sha256,scope="Diagnostic on the 23 exposed ARC-Challenge training questions. Physically run fixed 64 additional reasoning tokens and one terminal scoring. Compare to the existing early, 16-token and stand-alone short-answer arms; use outcome-informed shared action optimization only for action coverage. Complete branch must be selected ex ante for cost interpretation."))
    early_files={Path(n).name:(f/n,h) for n,h in early["receipts"].items()}
    matrices={s:{} for s in SEEDS};hashes={};wall={s:0. for s in SEEDS};b=None
    for n,(group,qs,ctrl,_,_) in panels(root,word).items():
        if group!="ARC-Challenge":continue
        s=int(Path(n).stem.split("-")[-1]);dest=out/n
        if not dest.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),s) for v in qs]
            t=perf_counter();rows=run_batch(b,v60.short,ps,model)
            atomic(dest,dict(registration=reg,rows=rows,wall=perf_counter()-t))
        batch=read(dest);assert batch["registration"]==reg
        hashes[n]=hash_file(dest);wall[s]+=batch["wall"]
        er=checked_batch(*early_files[n])["rows"]
        sh=checked_batch(p/"arc-all-short"/n,short["receipts"][n])["rows"]
        for v,r,c,e in zip(qs,batch["rows"],ctrl,er,strict=True):
            k=v["id"];assert k==r["id"]==c["problem_id"]==e["id"] and r["seed"]==s
            hit=lambda answer:int(grade_answer(answer,v["answer"],v["grader"]).correct)
            assert r["initial"]["reasoning"]==e["native"]["state"]["reasoning"]
            g=len(r["initial"]["reasoning"])+int(r["forced"])+len(r["suffix"])+r["readout"]["generated"]+2
            sub=len(r["initial"]["prompt"])+r["resubmitted"]+r["readout"]["submitted"]+sum(d["submitted"] for d in r["entry"])
            assert (g,g+sub)==(r["gen"],r["total"])
            old=short16["paired"][group][str(s)][k];x=sh[k]
            matrices[s][k]=[old[::2],[hit(r"\boxed{"+e["value"]+"}"),e["gen"],e["total"]],old[1::2],
                [hit(r["text"]),r["gen"],r["total"]],[hit(x["answer"]),x["gen"],x["gen"]+x["sub"]]]
    keys=sorted(matrices[SEEDS[0]]);assert len(keys)==23 and keys==sorted(matrices[SEEDS[1]])
    arr=np.array([[matrices[s][k] for k in keys] for s in SEEDS])
    original=arr[:,:,0].sum(axis=1)
    menus={}
    for name,ix in [("early_16",[1,2]),("early_16_64",[1,2,3]),("early_16_64_short",[1,2,3,4])]:
        menus[name]=optimize(arr[:,:,ix,:],original)
    sums=arr.sum(axis=1);report={}
    for i,s in enumerate(SEEDS):
        base,actual=sums[i,0],sums[i,3];v=arr[i]
        boot=v[np.random.default_rng(103313).integers(0,len(keys),(20000,len(keys)))].sum(axis=1)
        ci=[np.quantile(x,[.025,.975]).tolist() for x in (100*(boot[:,3,0]-boot[:,0,0])/len(keys),100*(1-boot[:,3,1]/boot[:,0,1]),100*(1-boot[:,3,2]/boot[:,0,2]))]
        report[s]=dict(arms=sums[i].tolist(),delta_pp=100*(actual[0]-base[0])/len(keys),saving_pct=100*(1-actual[1]/base[1]),
            total_saving_pct=100*(1-actual[2]/base[2]),seconds=wall[s],original_seconds=early["stats"][str(s)]["original_seconds"],
            fix=int(np.sum(v[:,3,0]>v[:,0,0])),spoil=int(np.sum(v[:,3,0]<v[:,0,0])),paired95=ci)
    atomic(out/"AUDIT.json",dict(independent=False,registration=reg,receipts=hashes,columns=["correct","generated","submitted_plus_generated"],
        arms=["original70","early","resume16","resume64","short"],by_seed=report,menu=menus,question_ids=keys,
        scope="Complete conditional branch bills. Shared-action integer optimization uses answer labels after the fact and measures feasibility, not learned routing. No formal release."))
    print("physical",report,"shared",menus,flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
