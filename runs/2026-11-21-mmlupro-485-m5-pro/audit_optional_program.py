"""Separate the cost of a paid probe from the cost of committing to accepted arithmetic answers."""
from pathlib import Path
import sys

import numpy as np
from audit_allocation_extended_menu import feasible
from buy_native_answer import ROOT,SEEDS
from collect_menu_training_returns import REL
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file


def run(root):
    split=root/ROOT/REL;study=split/"common-menu";program=study/"program-check";early=study/"early-probe"
    probe=read(early/"AUDIT.json")["rows"];pr=read(program/"RESULT.json")["rows"]
    new=read(program/"paired/AUDIT.json")["rows"];old=read(split/"source-q/alternatives/AUDIT.json")["rows"]["MathQA"]
    result={}
    for name,rows in (("new_source24",new),("exposed_math24",old)):
        ids=sorted(rows);a=np.empty((len(ids),4,2,3),int);ok=[]
        for i,k in enumerate(ids):
            p=pr[k];ok.append(bool(p["answer"]))
            for j,seed in enumerate(map(str,SEEDS)):
                if name=="new_source24":
                    v=rows[k]["states"][seed];x=[v["64.160"],v["128.96"],v["original"]]
                else:x=rows[k][seed]
                a[i,1:,j]=x
                a[i,0,j]=[p["correct"],p["gen"],p["gen"]+p["question_tokens"]] if p["answer"] else x[0]
        ok=np.array(ok);orig=a[:,3].sum(axis=0);anchor=np.where(ok,0,1)
        report={}
        for force in (True,False):
            for charge in (False,True):
                b=a.copy()
                for i,k in enumerate(ids):
                    if force and ok[i]:b[i,1:]=b[i,0]
                    if charge:
                        v=probe[k];b[i,:,:,1:]+=[v["gen"],v["total"]]
                report[f"{'mandatory' if force else 'optional'}/{'paid_all' if charge else 'no_probe'}"]=feasible(b,anchor,orig,orig[:,0]+1)
        result[name]=dict(accepted=int(sum(ok)),original=orig.tolist(),base=a[np.arange(len(ids)),anchor].sum(axis=0).tolist(),grid=report)
    atomic(program/"OPTIONAL_CEILING.json",dict(source=hash_file(program/"paired/AUDIT.json"),development=hash_file(split/"source-q/alternatives/AUDIT.json"),
        hints=hash_file(early/"AUDIT.json"),by_role=result,
        scope="Label-informed shared-question upper bounds. Hold measured arithmetic outputs, native alternatives, Original70 and budgets fixed. One factor allows overriding accepted arithmetic answers; the other charges both letter reads and full input on every question, even when a program is accepted. If a program abstains its duplicate action equals 64+160. Seek at least one extra correct per seed with half generated and nonincreasing total. CPU search cost applies and composite wall is unmeasured."))
    print(result)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
