"""Measure the incremental value of the archived 48-token finish on disputed native answers."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np

from combine_native_rotation_evidence import centered,evidence
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def run(root):
    folder=root/"short-option-rotation-development"
    arc=prepare(root)[0]["ARC-Challenge"]
    native=root/"native-thinking-end-development";final=root/"arc-short-final-development"
    na=read(native/"AUDIT.json");fa=read(final/"AUDIT.json");ra=read(folder/"AUDIT.json")
    reg=checked_batch(final/"REGISTRATION.json",fa["registration_sha256"])
    assert reg["gate_sha256"]==hash_file(native/"AUDIT.json")
    bias=np.array(read(folder/"LABEL_POSITION_AUDIT.json")["position_bias"])
    stats=defaultdict(Counter);individual={};fixes=defaultdict(list)
    other=root/"arc-original-action-at-gate";qa=read(other/"AUDIT.json")
    extra=root/"same-draft-repair-repeats-development";reps=read(extra/"AUDIT.json")
    repeated={(r["id"],r["seed"]):r for r in reps["states"]}
    possible=("keep_native","entry_only","short","short_repair_draw0","same_state_full_q","fresh_original","short_final")
    for name,entries in arc.items():
        batch=checked_batch(native/"batches"/name,na["receipts"][name])
        alt=checked_batch(final/"batches"/name,fa["receipts"][name])
        li=checked_batch(folder/name,ra["receipts"][name])
        full=checked_batch(other/"batches"/name,qa["receipts"][name])
        for (p,d,c),n,f,l,at_gate in zip(entries,batch["rows"],alt["rows"],li["rows"],full["rows"],strict=True):
            assert p["id"]==n["id"]==f["id"]==l["id"] and c["seed"]==n["seed"]==f["seed"]==l["seed"]
            vals=options(p["question"]);hit=lambda text:int(grade_answer(text,p["answer"],p["grader"]).correct)
            native_score=centered(n["readout"]["scores"]);draws=l["readouts"]["entry"][:2]
            prior=evidence(draws,bias);combined=native_score+.25*prior
            pick=int(combined.argmax());answer=r"\boxed{"+vals[pick]+"}"
            basehit=hit(answer);correct=hit(f["answer"])
            additional_gen=f["gen"]-n["length"]
            additional_sub=f["sub"]-len(n["state"]["prompt"])
            assert additional_gen==len(f["draft_ids"])+(f["readout"] or {}).get("generated",0)
            assert additional_sub==f["prompt_length"]+(f["readout"] or {}).get("submitted",0)
            startgen=n["gen"]+len(draws);starttotal=startgen+n["sub"]+sum(d["submitted"] for d in draws)
            dk=f'{p["id"]}/{c["seed"]}'
            individual[dk]=dict(native=n["correct"],fused=basehit,short_final=correct,gen=additional_gen,submitted=additional_sub,
                                top_disagree=bool(native_score.argmax()!=prior.argmax()),fused_changed=bool(native_score.argmax()!=pick))
            saved=repeated[(p["id"],c["seed"])]
            assert saved["first"][1]==d["gen"] and saved["first"][2]==d["sub"]
            raw=at_gate["raw"];assert at_gate["id"]==p["id"] and at_gate["seed"]==c["seed"]
            assert at_gate["generated"]==n["length"]+raw["cost"]["generated_tokens"]
            rh,rg,rs=saved["repair"][0]
            choices=[(n["correct"],0,0),(hit(r"\boxed{"+vals[int(prior.argmax())]+"}"),0,0),
                     (saved["first"][0],d["gen"],d["sub"]),(rh,rg+d["gen"],rs+d["sub"]),
                     (at_gate["correct"],raw["cost"]["generated_tokens"],raw["cost"]["input_tokens_submitted"]),
                     (int(c["correct"]),c["output_tokens"],c["input_tokens_submitted"]),(correct,additional_gen,additional_sub)]
            for label,(h,g,sub) in zip(possible,choices,strict=True):
                if h>basehit: fixes[label,c["seed"]].append((g,sub,p["id"]))
            for rule,buy in (("never",False),("different_top",native_score.argmax()!=prior.argmax()),
                             ("fusion_changes_winner",pick!=native_score.argmax()),
                             ("both_support_native",native_score.argmax()==prior.argmax()),
                             ("hindsight_only_fixes",correct>basehit)):
                h=correct if buy else basehit
                stats[rule+"/"+str(c["seed"])].update(n=1,correct=h,generated=startgen+int(buy)*additional_gen,
                    total=starttotal+int(buy)*(additional_gen+additional_sub),purchased=int(buy),fixed=int(h>basehit),
                    spoiled=int(h<basehit),original=int(c["correct"]),original_gen=c["output_tokens"],
                    original_total=c["input_tokens_submitted"]+c["output_tokens"])
    parent=read(folder/"NATIVE_COMBINATION.json")["results"]["2"]["stats"]
    for s in (103303,103307):
        assert stats[f"never/{s}"]["correct"]==parent[f"0.25/{s}"]["correct"]
        assert stats[f"never/{s}"]["total"]==parent[f"0.25/{s}"]["total"]
    ceilings={}
    for label in possible:
        for seed in (103303,103307):
            base=stats[f"never/{seed}"];remaining=base["original_gen"]//2-base["generated"]
            candidates=sorted(fixes[label,seed]);chosen=[];spent=0
            for cost,submitted,key in candidates:
                if cost+spent>remaining:break
                chosen.append(key);spent+=cost
            ceilings[f"{label}/{seed}"]=dict(available_fixes=len(candidates),affordable_fixes=len(chosen),
                corrected_ids=chosen,correct=base["correct"]+len(chosen),gen=base["generated"]+spent,
                total=base["total"]+sum(g+sub for g,sub,_ in candidates[:len(chosen)]))
    atomic(folder/"DISPUTED_SHORT_FINAL.json",dict(independent=False,runner=hash_file(Path(__file__)),
        sources=[hash_file(folder/"NATIVE_COMBINATION.json"),hash_file(final/"AUDIT.json")],
        stats=stats,rows=individual,single_alternative_hindsight=ceilings,alternative_sources=[hash_file(other/"AUDIT.json"),hash_file(extra/"AUDIT.json")],wall_seconds=None,scope="Exploratory development probe of disagreement as a trigger. The two-rotation 0.25 fusion configuration had already been inspected on ARC. Charge the native prefix once and charge both paid entry calls, native numeric readout, optional 48-token final and any fallback numeric readout. Hindsight buys only fixes and is a label-dependent upper bound."))
    print([(k,s["correct"],s["generated"]) for k,s in stats.items()])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
