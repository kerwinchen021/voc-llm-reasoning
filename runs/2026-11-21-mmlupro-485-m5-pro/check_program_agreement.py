"""Check whether deterministic pre-answer votes can identify errors in accepted arithmetic outputs."""
import fcntl
from pathlib import Path
import sys

import numpy as np
import portable_voc
from buy_native_answer import ROOT
from collect_menu_training_returns import REL
from collect_program_strata_returns import roster
from collect_sciq_word_reviews import bind,register
from measure_preanswer_evidence import measure
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import lines
from voc_baseline.grading import extract_answer,numeric_value


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    study=root/ROOT/REL/"common-menu";prog=study/"program-check";early=study/"early-probe"
    out=prog/"agreement";out.mkdir(exist_ok=True)
    results=read(prog/"RESULT.json")["rows"]
    familiar={q["id"]:q for q in lines(study.parent.parent/"prospective-math/cohort.jsonl")}
    novel,_,_,_=roster(prog);bank={**novel,**familiar}
    ids=sorted(k for k in bank if results[k]["answer"])
    old={}
    for name,h in read(early/"AUDIT.json")["receipts"].items():
        for k,v in checked_batch(early/name,h)["rows"].items():
            if k in ids:old[k]=v
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),parent=hash_file(prog/"RESULT.json"),
        probe=hash_file(early/"AUDIT.json"),ids=ids,scope="All 20 accepted new author-training items and all 5 accepted exposed MathQA development items. Reuse previously measured deterministic evidence, acquire every missing pair of five-letter reads. Verify whether either rotation or their mean supports the program's chosen offered number. This is an error-detection diagnostic, no threshold fit."))
    b=None;groups={};receipts={};all_rows={}
    for k in ids:
        if k in old:draws=old[k]
        else:
            f=out/(k.replace(":","-")+".json")
            if not f.is_file():
                if b is None:
                    _,_,plan,_=bind(root);b,_,_=v60.gate.backend_for(REG,plan)
                atomic(f,dict(registration=reg,draws=measure(b,bank[k]["question"])))
            z=read(f);assert z["registration"]==reg;draws=z["draws"];receipts[k]=hash_file(f)
        q=bank[k];pr=results[k];values=list(map(numeric_value,options(q["question"])))
        target=values.index(numeric_value(extract_answer(pr["answer"])))
        aligned=np.array([np.array(d["logits"])[np.argsort(d["order"])] for d in draws])
        rank=int(np.argmax(aligned.mean(axis=0)));votes=int(sum(d["choice"]==target for d in draws))
        direct=int(values[rank]==numeric_value(q["answer"]))
        row=dict(program_correct=pr["correct"],readout_correct=direct,votes=votes,mean_agrees=rank==target)
        all_rows[k]=row
        panel=groups.setdefault(pr["panel"],{})
        for tag in ["all","votes_"+str(votes),"mean_agrees" if rank==target else "mean_disagrees"]:
            cell=panel.setdefault(tag,[0,0,0]);cell[0]+=1;cell[1]+=pr["correct"];cell[2]+=direct
    atomic(out/"AUDIT.json",dict(registration=reg,receipts=receipts,counts=groups,columns=["questions","program_correct","letter_read_correct"],rows=all_rows))
    print(groups)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(root)
