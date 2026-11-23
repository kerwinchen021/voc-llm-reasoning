"""Check whether prompt extrapolation explains the observed short-action routing shift."""
from pathlib import Path
import json
import sys
import numpy as np
from collect_sciq_word_reviews import roster
from fit_science_entry_q import features,learn,summary
from fit_sciq_short_purchase import folds
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels


def compare(train,test):
    choices,_=learn(train,test)
    limits=np.array([features(v["question"])[1] for v in train])
    z=np.array([features(v["question"])[1] for v in test])
    out=np.any((z<limits.min(axis=0))|(z>limits.max(axis=0)),axis=1)
    guarded=np.where(out & (choices==3),0,choices)
    return choices,guarded,out


def run(root):
    f=root/"short-option-rotation-development";src=f/"mmlu-transfer/science-training/sciq";word=src/"word-numbers";m=word/"action-matrix"
    ra=read(m/"ENTRY_Q.json");v=checked_batch(m/"MATRIX.json",ra["matrix_hash"])
    rows=[]
    for form,qs in [("digit",list(map(json.loads,(src/"train.jsonl").read_text().splitlines()))),("word",roster(word,"training"))]:
        for q in qs:rows.append(dict(id=q["id"],question=q["question"],form=form,outcomes=[v["matrix"][q["id"]][s] for s in ("103303","103307")]))
    grp=folds(rows,5);old=np.zeros(len(rows),int);new=old.copy();outside=old.copy()
    for j in range(5):
        tr=[r for r in rows if grp[r["id"]]!=j];ix=[i for i,r in enumerate(rows) if grp[r["id"]]==j]
        old[ix],new[ix],outside[ix]=compare(tr,[rows[i] for i in ix])
    before=summary(rows,old);after=summary(rows,new);assert before==ra["grouped_cv"]
    held={}
    for form in ("digit","word"):
        tr=[r for r in rows if r["form"]!=form];te=[r for r in rows if r["form"]==form]
        base,g,o=compare(tr,te)
        held[form]=dict(outside=int(o.sum()),changed=int((base!=g).sum()),before=summary(te,base),after=summary(te,g))
    source_pass=all(held[form]["after"]["actual"][s][0]>=held[form]["after"]["early"][s][0] for form in held for s in range(2))
    by_panel={}
    for panel,qs,_,_,_ in panels(root,word).values():
        by_panel.setdefault(panel,{}).update((q["id"],q) for q in qs)
    shift={}
    for panel,qs in by_panel.items():
        ch,g,o=compare(rows,list(qs.values()));changed=ch!=g
        shift[panel]=dict(n=len(ch),outside=int(o.sum()),short=int((ch==3).sum()),outside_short=int(changed.sum()),guarded_short=int((g==3).sum()))
    atomic(m/"SUPPORT.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(m/"ENTRY_Q.json"),
        grouped=dict(outside=int(outside.sum()),changed=int((old!=new).sum()),before=before,after=after),
        held_forms=held,development_prompt_diagnostic=shift,passes_source_form_check=source_pass,
        scope="Post-hoc explanatory diagnostic motivated by observed routing shift, not a frozen release. No target answers used. Flag numerical prompt features outside any marginal training range. Test falling back from the short arm to early on flagged prompts. Grouped and form-holdout source fits, compare exact source branch costs; target reports actions and support counts only."))
    print("holdouts",[(k,v["before"]["actual"],v["after"]["actual"]) for k,v in held.items()],"pass",source_pass,"shift",shift)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
