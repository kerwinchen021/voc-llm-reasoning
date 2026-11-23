"""Measure a bounded option-aware repair conditional on an already-produced hidden draft."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import sys
from time import perf_counter

from arc_short_vote_development import CAP,TEMP
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
import portable_voc


def prepare(root):
    folders={};hashes={}
    first=root/"first-short-transfer-development";audit=read(first/"AUDIT.json")
    hashes["first_short"]=portable_voc.hash_file(first/"AUDIT.json")
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        base=root/name;ro=base/"cohort.jsonl";m=base/"metal/manifest.json"
        binding=read(first/"REGISTRATION.json")["sources"][panel]
        assert portable_voc.hash_file(m)==binding["manifest"] and portable_voc.hash_file(ro)==binding["roster"]
        q={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())}
        batches={}
        for file,h in audit["receipts"][panel].items():
            short=checked_batch(first/panel/file,h)
            c=checked_batch(base/"metal/batches"/file,short["original_sha"])["arms"]["original70"]
            batches[file]=[(q[i],d,r) for i,d,r in zip(short["ids"],short["draws"],c["rows"],strict=True)]
        folders[panel]=batches
    arc=root/"arc-short-vote-development";a=read(arc/"AUDIT.json");hashes["arc"]=portable_voc.hash_file(arc/"AUDIT.json")
    ds=root/"arc-author-train-numeric-development"
    for panel,info in read(ds/"AUDIT.json")["panels"].items():
        ro=ds/info["file"];assert portable_voc.hash_file(ro)==info["roster_sha256"]
        q={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())};batches={}
        for file,h in a["receipts"].items():
            if not file.startswith(panel+"-"):continue
            batch=checked_batch(arc/"batches"/file,h);vote=batch["arms"]["vote"]["rows"];base=batch["arms"]["original70"]["rows"]
            batches[file]=[(q[i],v["draws"][0],c) for i,v,c in zip(batch["ids"],vote,base,strict=True)]
        folders[panel]=batches
    return folders,hashes


def repair(b,short,batch):
    start=perf_counter();requests=[];indices=[];pending={}
    for i,(q,d,c) in enumerate(batch):
        assert q["id"]==d["id"]==c["problem_id"]
        if d["readout"] is None:continue
        text=(q["question"]+"\n\nEarlier attempt:\n"+d["draft"]+
              "\n\nCheck which offered value answers exactly what the question asks. Reuse valid reasoning and correct any error in quantities, units, or interpretation. Give one short justification and put the selected numerical value in \\boxed{}.")
        prompts=b.prepare_control(text);seed=derived_seed(c["seed"],q["id"],"voc-first-short-repair-v1")
        requests.append((prompts,CAP,seed,replace(b.sampling,temperature=TEMP)));indices.append(i)
    draws=b.generate_to_box(requests) if requests else []
    for i,req,r in zip(indices,requests,draws,strict=True):
        q,d,c=batch[i];offered=options(q["question"]);matched=proposal(short.complete_box(r.text) or "",offered)
        score=None
        if matched is None:
            tail=r.token_ids[:-1] if r.finish_reason=="eos" else r.token_ids
            suffix=[b.encode(v+"}") for v in offered]
            prompt=req[0]+tail+b.encode("\n\nFinal answer: "+r"\boxed{")
            score=readout(b,scorer_for(b),prompt,suffix,offered);matched=offered[score["choice"]]
        pending[i]=dict(seed=req[2],draft=r.text,ids=r.token_ids,finish=r.finish_reason,prompt_len=len(req[0]),value=matched,
                        readout=score,gen=len(r.token_ids)+(score["generated"] if score else 0),sub=len(req[0])+(score["submitted"] if score else 0))
    rows=[]
    for i,(q,d,c) in enumerate(batch):
        rows.append(dict(id=q["id"],seed=c["seed"],first=d["value"],repair=pending.get(i)))
    return dict(rows=rows,seconds=perf_counter()-start)


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,binding=inputs(root,model);b,_,_=v60.gate.backend_for(REG,plan)
    groups,hashes=prepare(root);out=root/"first-short-repair-development";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json";design=dict(model=binding["files"],q=q.sha256,prior=hashes,cap=CAP,temp=TEMP,
        runner=portable_voc.hash_file(Path(__file__)),rule="First short draft already paid, including initial readout when no proposed box matched. Repair only those readout cases, with original question, options, and previous draft. Same 96-token cap. Choose whether to accept all repairs or only a directly matched second box, or keep original path, on old MMLU32 subject to both half-generation budgets. Freeze before applying to other development panels. Full repair prompt resubmission is charged. No independent evaluation.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    digest=portable_voc.hash_file(reg);results={};receipts={};modes=("none","direct_only","all")
    for section,batches in groups.items():
        folder=out/section;folder.mkdir(exist_ok=True);files={};summary={mode:{} for mode in modes};elapsed=0
        for name,batch in batches.items():
            path=folder/name
            if not path.exists():atomic(path,dict(registration=digest,**repair(b,v60.short,batch)))
            item=read(path);assert item["registration"]==digest
            elapsed+=item["seconds"];files[name]=portable_voc.hash_file(path)
            for (p,d,c),r in zip(batch,item["rows"],strict=True):
                a=r["repair"];assert r["id"]==p["id"]==d["id"] and r["seed"]==c["seed"] and r["first"]==d["value"]
                assert (a is not None)==(d["readout"] is not None)
                if a:
                    ro=a["readout"] or {};assert a["gen"]==len(a["ids"])+ro.get("generated",0) and a["sub"]==a["prompt_len"]+ro.get("submitted",0)
                first=int(grade_answer(r"\boxed{"+d["value"]+"}",p["answer"],p["grader"]).correct)
                for mode in modes:
                    attempted=mode!="none" and a is not None;adopt=attempted and (mode=="all" or a["readout"] is None)
                    value=a["value"] if adopt else d["value"]
                    h=int(grade_answer(r"\boxed{"+value+"}",p["answer"],p["grader"]).correct)
                    gen=d["gen"]+(a["gen"] if attempted else 0);sub=d["sub"]+(a["sub"] if attempted else 0)
                    stat=summary[mode].setdefault(str(r["seed"]),Counter())
                    stat.update(n=1,correct=h,generated=gen,total=gen+sub,repairs=int(attempted),adopted=int(adopt),changes=int(value!=d["value"]),fixes=int(h>first),losses=int(h<first),
                                control_correct=int(c["correct"]),control_generated=c["output_tokens"],control_total=c["output_tokens"]+c["input_tokens_submitted"])
        if section=="old":
            def rank(mode):
                v=summary[mode].values()
                return min(r["correct"]-r["control_correct"] for r in v),sum(r["correct"] for r in v),-sum(r["total"] for r in v)
            accepted=[m for m in modes if all(2*r["generated"]<=r["control_generated"] for r in summary[m].values())]
            choice=max(accepted,key=rank)
        results[section]=dict(selected=summary[choice],modes=summary,repair_component_seconds=elapsed)
        receipts[section]=files;print(section,choice,[(k,[r["correct"] for r in v.values()]) for k,v in summary.items()],flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,registration=digest,selected=choice,receipts=receipts,by_panel=results,
                    scope="Actual same-seed second-pass decoding on eligible short states, in original batch order with eligible subbatch. First draws and control from verified archives; repair-only time is measured, combined wall time unmeasured."))


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
