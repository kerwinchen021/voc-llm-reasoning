"""Regrade live decisions, check all bills and bound the cost of a single shared rescue."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def run(root):
    folder=root/"short-option-rotation-development";live=folder/"live-complete"
    a=read(live/"AUDIT.json");ref=read(folder/"MATCHED_NATIVE_TRANSFER.json")
    costs=[r["gen"]+2 for name,h in ref["receipts"].items() if name.startswith("source-")
           for r in checked_batch(folder/"matched-prefixes"/name,h)["rows"]]
    assert len(costs)==192
    forecast=float(np.mean(costs))
    inputs=prepare(root)[0]["ARC-Challenge"]
    qa=root/"arc-original-action-at-gate";q_audit=read(qa/"AUDIT.json")
    fix=root/"first-short-repair-development";f_audit=read(fix/"AUDIT.json")
    source=[];paired={}
    for rel,h in a["receipts"].items():
        path=folder/rel;batch=checked_batch(path,h);name=path.name
        tail=checked_batch(qa/"batches"/name,q_audit["receipts"][name])["rows"]
        short=checked_batch(fix/"ARC-Challenge"/name,f_audit["receipts"]["ARC-Challenge"][name])["rows"]
        for (p,d,c),r,other,repair in zip(inputs[name],batch["rows"],tail,short,strict=True):
            assert p["id"]==r["id"]==other["id"]==repair["id"] and c["seed"]==r["seed"]==other["seed"]==repair["seed"]
            hit=lambda value:int(grade_answer(r"\boxed{"+value+"}",p["answer"],p["grader"]).correct)
            native=r["native"];reads=r["entry"];ro=native["readout"]
            gen=len(native["state"]["reasoning"])+ro["generated"]+sum(x["generated"] for x in reads)
            sub=len(native["state"]["prompt"])+ro["submitted"]+sum(x["submitted"] for x in reads)
            assert (gen,sub+gen)==(r["gen"],r["total"])
            v=[hit(r["value"]),gen,sub+gen];ctrl=[int(c["correct"]),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]]
            # Archived full Q tail is reusable only on an exactly identical native prefix.
            npath=root/"native-thinking-end-development";na=read(npath/"AUDIT.json")
            baseline=checked_batch(npath/"batches"/name,na["receipts"][name])
            key=p["id"];saved=next(z for z in baseline["rows"] if z["id"]==key)
            same=saved["state"]["reasoning"]==native["state"]["reasoning"]
            rep=repair["repair"];tailcost=other["raw"]["cost"]
            options={"short":(hit(d["value"]),d["gen"],d["gen"]+d["sub"]),
                     "short_repair":(hit(rep["value"] if rep else d["value"]),d["gen"]+(rep["gen"] if rep else 0),
                                     d["gen"]+d["sub"]+(rep["gen"]+rep["sub"] if rep else 0)),
                     "original":ctrl}
            if same:
                options["native_full_q"]=[other["correct"],tailcost["generated_tokens"],tailcost["input_tokens_submitted"]+tailcost["generated_tokens"]]
            target=paired.setdefault(key,{})
            assert c["seed"] not in target
            target[c["seed"]]=(v,ctrl,options)
    keys=sorted(paired);seeds=(103303,103307)
    assert len(keys)==23 and all(sorted(v)==list(seeds) for v in paired.values())
    bootstrap=np.random.default_rng(3402).integers(23,size=(10000,23))
    summary={}
    for seed in seeds:
        vals=np.array([paired[k][seed][0] for k in keys]);ctrl=np.array([paired[k][seed][1] for k in keys])
        h,g,t=map(int,vals.sum(axis=0));ch,cg,ct=map(int,ctrl.sum(axis=0))
        s=a["stats"][str(seed)]
        assert [h,g,t,ch,cg,ct]==[s[k] for k in ("correct","gen","total","original","original_gen","original_total")]
        d=vals[:,0]-ctrl[:,0]
        summary[seed]=dict(**s,delta_pp=float(100*d.mean()),paired_95_pp=(100*np.quantile(d[bootstrap].mean(axis=1),[.025,.975])).tolist(),
                           saved_gen_pct=100*(1-g/cg),saved_total_pct=100*(1-t/ct),
                           saved_wall_pct=100*(1-s["seconds"]/s["original_seconds"]),
                           training_mean_forecast_wape_pct=float(100*np.abs(vals[:,1]-forecast).sum()/g),
                           meets_both=h>ch and 2*g<=cg)
    rescue={}
    for action in ("short","short_repair","native_full_q","original"):
        viable=None
        for count in (0,1,2):
            passing=[]
            for subset in combinations(keys,count):
                totals=[]
                for seed in seeds:
                    base=summary[seed];vals=np.array([base["correct"],base["gen"],base["total"]])
                    if any(action not in paired[k][seed][2] for k in subset):break
                    for k in subset:
                        first,_,menu=paired[k][seed];h,g,t=menu[action]
                        vals+=[h-first[0],g,t]
                    if vals[0]<=base["original"] or 2*vals[1]>base["original_gen"]:break
                    totals.append(list(map(int,vals)))
                if len(totals)==2:passing.append((totals,subset))
            if passing:
                best,ids=min(passing,key=lambda t:sum(v[1] for v in t[0]))
                viable=dict(min_questions=count,number_of_feasible_subsets=len(passing),
                            example=ids,by_seed=dict(zip(seeds,best)))
                break
        rescue[action]=viable
    atomic(live/"VERIFIED.json",dict(independent=False,source=hash_file(live/"AUDIT.json"),runner=hash_file(Path(__file__)),
           forecast_source=hash_file(folder/"MATCHED_NATIVE_TRANSFER.json"),source_mean_gen=forecast,by_seed=summary,
           hindsight_rescue_up_to_two=rescue,rescue_sources=[hash_file(qa/"AUDIT.json"),hash_file(fix/"AUDIT.json")],
           scope="Recompute each bill and grade, same paired-question resamples in both seed summaries. WAPE uses a constant expected generation cost fitted only on 192 MMLU source states before inspecting test outcomes. Timing sums actually measured per-batch wall times; Original70 recorded in earlier sessions. Optional rescue search charges the whole additional solver, or same-state Q tail only when tokens match. Exhaustively tests shared subsets of at most two already exposed questions. Hindsight subset identities cannot serve as a validation rule."))
    print(summary,rescue)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
