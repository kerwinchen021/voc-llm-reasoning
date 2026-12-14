"""Regrade the new paired rows and verify changes from the extra training questions."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from fit_short_repair_value import data
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed


def reconcile(root):
    folder=root/"additional-short-repair-development"
    audit=read(folder/"AUDIT.json")
    reg=checked_batch(folder/"REGISTRATION.json",audit["registration"])
    assert len(audit["receipts"])==8 and reg["seeds"]==[103303,103307]
    reference=data(root)["ARC"]
    values={f'{r["id"]}/{r["seed"]}':(r["panel"],r["seed"],r["v"],r["control"]) for r in reference}
    cost=Counter()
    for section,name in zip(("old","fresh"),PANELS,strict=True):
        base=root/name
        roster=base/"cohort.jsonl"
        assert hash_file(roster)==reg["parents"][section]["roster"]
        bank={r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
        manifest=checked_batch(base/"metal/manifest.json",reg["parents"][section]["manifest"])
        for prefix in reg["selected"][section]:
            for seed in reg["seeds"]:
                fname=f"{prefix}-{seed}.json"
                rel=section+"/"+fname
                b=checked_batch(folder/rel,audit["receipts"][rel])
                h=manifest["receipts"][fname]
                original=checked_batch(base/"metal/batches"/fname,h)
                assert b["registration"]==audit["registration"] and b["base"]==h
                assert b["ids"]==original["ids"] and original["seed"]==seed
                cost["seconds"]+=b["first_seconds"]+b["fixes"]["seconds"]
                for q,d,r,c in zip(b["ids"],b["draws"],b["fixes"]["rows"],original["arms"]["original70"]["rows"],strict=True):
                    key=f"{q}/{seed}"
                    assert key not in values and q==d["id"]==r["id"]==c["problem_id"]
                    assert r["seed"]==c["seed"]==seed and r["first"]==d["value"]
                    assert d["draw_seed"]==derived_seed(seed,q,"voc-arc-short-vote-v1-0")
                    valid=lambda s:int(grade_answer(r"\boxed{"+s+"}",bank[q]["answer"],bank[q]["grader"]).correct)
                    ro=d["readout"] or {}
                    billed=lambda gen,sub:np.array([gen,gen+sub],dtype=int)
                    first=billed(len(d["draft_ids"])+ro.get("generated",0),d["prompt_tokens"]+ro.get("submitted",0))
                    assert np.array_equal(first,billed(d["gen"],d["sub"]))
                    ctrl=np.r_[int(c["correct"]),billed(c["output_tokens"],c["input_tokens_submitted"])]
                    repaired=first.copy();answer=d["value"];a=r["repair"]
                    if a:
                        assert a["seed"]==derived_seed(seed,q,"voc-first-short-repair-v1")
                        ar=a["readout"] or {}
                        charge=billed(len(a["ids"])+ar.get("generated",0),a["prompt_len"]+ar.get("submitted",0))
                        assert np.array_equal(charge,billed(a["gen"],a["sub"]))
                        repaired+=charge;answer=a["value"]
                    cost.update(first=1,repairs=int(a is not None),generated=int(repaired[0]),total=int(repaired[1]))
                    values[key]=(section,seed,np.stack([np.r_[valid(d["value"]),first],np.r_[valid(answer),repaired],
                                                       np.r_[ctrl[0],first+ctrl[1:]]]),ctrl)
    assert cost==audit["collection_cost"] and len(values)==124
    rng=np.random.default_rng(91237)
    result={}
    for group,x in audit["comparisons"].items():
        by_panel={}
        for key,(p,s,v,c) in values.items():
            if (group=="ARC" and not p.startswith("ARC-")) or (group!="ARC" and p!=group):continue
            old,new=(choice[key] for choice in x["choices"])
            by_panel.setdefault(f"{p}:{s}",[]).append((v[old],v[new],c,old!=new))
        for k,samples in by_panel.items():
            prev,new,ctrl,changed=zip(*samples,strict=True)
            totals=np.array([np.sum(a,axis=0) for a in (prev,new,ctrl)])
            n=len(samples)
            for i,label in enumerate(("before","after")):
                b=x[label][k];assert b["n"]==n and [b["correct"],b["generated"],b["total"]]==totals[i].tolist()
                assert [b["control_correct"],b["control_generated"],b["control_total"]]==totals[2].tolist()
            assert sum(changed)==x["changed"][k.replace(":","/")]
            delta=np.array(new)-np.array(prev)
            boot=delta[rng.integers(n,size=(10000,n))].mean(axis=1)
            result[k]=dict(n=n,changed=sum(changed),fixes=int((delta[:,0]>0).sum()),losses=int((delta[:,0]<0).sum()),
                           delta_correct_gen_total=delta.sum(axis=0).tolist(),
                           delta_accuracy_pp=float(delta[:,0].mean()*100),accuracy_delta_95_pp=(100*np.quantile(boot[:,0],[.025,.975])).tolist(),
                           generated_savings_pct=float(100*(1-totals[1,1]/totals[2,1])),
                           total_savings_pct=float(100*(1-totals[1,2]/totals[2,2])))
    atomic(folder/"VERIFIED.json",dict(independent=False,source=hash_file(folder/"AUDIT.json"),runner=hash_file(Path(__file__)),
           verified_new_states=64,results=result,scope="Rescore first drafts and repairs; verify exact generations, inputs, question IDs and both RNG salts. Reconcile every archived policy decision against stored controls. Paired accuracy interval resamples questions within panel and seed with fitted rules held fixed; excludes training variation."))


if __name__=="__main__":
    reconcile(Path(sys.argv[1]).resolve())
