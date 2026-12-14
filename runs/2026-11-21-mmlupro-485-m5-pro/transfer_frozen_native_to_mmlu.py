"""Test the frozen native-and-entry policy on both MMLU roster complements."""
from collections import Counter,defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from calibrate_native_end_gap import gaps_for
from fit_matched_native_rotation import reconstruct
from mmlupro_blind_option_vectors import atomic
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
import portable_voc
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from reserve_fresh_numeric_panels import SOURCE
from run_native_end_gate import collect
from run_native_entry_dispute_smoke import decide,entry_two
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer


def roster(root,model):
    fitted=set(model["training_ids"]);panels={};refs={};banks={};questions={}
    for group,name in zip(("old","fresh"),PANELS,strict=True):
        d=root/name;mp=d/"metal/manifest.json";m=read(mp);assert m["status"]=="complete"
        ro=d/"cohort.jsonl"
        bank={p.id:p for p in load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(ro)))[0]}
        assert set(bank).isdisjoint(questions)
        questions.update({k:v.question for k,v in bank.items()});banks[group]=bank
        batches={}
        for n,h in sorted(m["receipts"].items()):
            raw=checked_batch(d/"metal/batches"/n,h);keys=set(raw["ids"])
            if keys.isdisjoint(fitted):batches[n]=h
            else:assert keys<=fitted
        assert len(batches)==12 and len(set(bank)-fitted)==48
        panels[group]=batches;refs[group]=dict(manifest=hash_file(mp),roster=hash_file(ro))
    held=set(questions)-fitted
    assert len(fitted)==len(held)==96
    grams={k:SOURCE.overlap.trigrams(stem(v)) for k,v in questions.items()}
    matches=SOURCE.overlap.nearest({k:grams[k] for k in fitted},{k:grams[k] for k in held})
    close={k:v for k,v in matches.items() if v[1]>=SOURCE.overlap.CUTOFF}
    return banks,panels,refs,close


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    parent=root/"short-option-rotation-development";out=parent/"mmlu-transfer";out.mkdir(exist_ok=True)
    mpath=parent/"live-smoke/MODEL.json";reg0=read(parent/"live-smoke/REGISTRATION.json")
    model=checked_batch(mpath,reg0["model_hash"])
    qm,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    assert binding["files"]==reg0["model_files"] and qm.sha256==reg0["q"]
    banks,batches,refs,close=roster(root,model)
    calfile=root/"native-thinking-end-development/CALIBRATION.json";cal=read(calfile)
    seal=dict(model=hash_file(mpath),runner=hash_file(Path(__file__)),original_live_runner=reg0["runner"],sources=refs,
              matched_native_code=hash_file(Path(reconstruct.__code__.co_filename)),calibration=hash_file(calfile),
              batches=batches,near_duplicates_in_training=close,
              design="All recorded eight-question batches from two 96-question development rosters outside the 96 fitted question IDs. Reconstruct native states on Original70 tokens and physically read numeric scores and both entry prompts. Also run the frozen full policy on the lexically first paired batch of each roster. No target labels or outputs used for selection. The old roster contributed length-only gate calibration and both rosters have previous experiment exposure.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==json.loads(json.dumps(seal))
    else:atomic(reg,seal)
    digest=hash_file(reg);backend=None;receipts={}
    summaries=defaultdict(Counter);comparators=defaultdict(Counter);live_summaries=defaultdict(Counter);paired={}
    for group,name in zip(("old","fresh"),PANELS,strict=True):
        bank=banks[group];folder=out/group;folder.mkdir(exist_ok=True)
        first=sorted(batches[group])[0].split("-")[0]
        for file,h in batches[group].items():
            b=checked_batch(root/name/"metal/batches"/file,h);ps=[bank[k] for k in b["ids"]];seed=b["seed"]
            actual=file.startswith(first+"-");path=folder/file;ctrl=b["arms"]["original70"]
            if not path.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                start=perf_counter();rows=[]
                for p,c in zip(ps,ctrl["rows"],strict=True):
                    assert (p.id,seed)==(c["problem_id"],c["seed"])
                    gaps=cal["cases"].get(f"{p.id}/{seed}")
                    if gaps is None:gaps=gaps_for(backend,c)
                    n,ids=reconstruct(backend,v60.short,c,gaps,model["native_threshold"])
                    entry=entry_two(backend,p.question);choice,prob=decide(model,n,entry)
                    rows.append(dict(id=p.id,seed=seed,native=n,ids=list(ids),entry=entry,chosen=choice,probability=prob))
                archive_seconds=perf_counter()-start
                live_rows=[];seconds=None
                if actual:
                    start=perf_counter();nb=collect(backend,v60.short,[(p,seed) for p in ps],model["native_threshold"])
                    for p,n in zip(ps,nb["rows"],strict=True):
                        entry=entry_two(backend,p.question);choice,prob=decide(model,n,entry)
                        live_rows.append(dict(id=p.id,seed=seed,native=n,entry=entry,chosen=choice,probability=prob))
                    seconds=perf_counter()-start
                atomic(path,dict(registration=digest,rows=rows,archive_component_seconds=archive_seconds,live=live_rows,live_seconds=seconds))
            record=read(path);assert record["registration"]==digest and bool(record["live"])==actual
            receipts[group+"/"+file]=hash_file(path);key=f"{group}/{seed}"
            other=[n for n in b["arms"] if n!="original70"]
            for armname in other:
                alt=b["arms"][armname]
                scores=[int(grade_answer(r["answer"],p.answer,p.grader).correct) for r,p in zip(alt["rows"],ps,strict=True)]
                assert all(s==r["correct"] for s,r in zip(scores,alt["rows"]))
                comparators[key+"/"+armname].update(n=len(ps),correct=sum(scores),gen=alt["generated"],total=alt["generated"]+alt["submitted"],seconds=alt["seconds"])
            for j,(p,c,r) in enumerate(zip(ps,ctrl["rows"],record["rows"],strict=True)):
                def outcome(row):
                    assert row["id"]==p.id and row["seed"]==seed
                    n=row["native"];ds=row["entry"];i,pr=decide(model,n,ds)
                    assert row["chosen"]==i and abs(pr-row["probability"])<1e-8 and len(ds)==2
                    value=options(p.question)[i];hit=int(grade_answer(r"\boxed{"+value+"}",p.answer,p.grader).correct)
                    g=n["gen"]+sum(d["generated"] for d in ds)
                    return hit,g,g+n["sub"]+sum(d["submitted"] for d in ds)
                hit,g,t=outcome(r);ch=int(c["correct"]);cg=c["output_tokens"];ct=cg+c["input_tokens_submitted"]
                summaries[key].update(n=1,correct=hit,gen=g,total=t,original=ch,original_gen=cg,original_total=ct)
                paired[f"{p.id}/{seed}"]=[group,hit,g,t,ch,cg,ct]
                if actual:
                    live=record["live"][j];hh,gg,tt=outcome(live)
                    live_summaries[key].update(n=1,correct=hh,gen=gg,total=tt,original=ch,original_gen=cg,original_total=ct,
                        native_prefix_matches=int(r["ids"]==live["native"]["state"]["reasoning"]),
                        matches=int(r["chosen"]==live["chosen"]))
            if actual:live_summaries[key].update(seconds=record["live_seconds"],original_seconds=ctrl["seconds"])
            print(group,file,flush=True)
    assert len(paired)==192 and sum(s["n"] for s in live_summaries.values())==32
    for k,s in summaries.items():
        delta=np.array([v[1]-v[4] for key,v in paired.items() if k==v[0]+"/"+key.split("/")[-1]])
        assert len(delta)==48
        rng=np.random.default_rng(1021);boot=delta[rng.integers(48,size=(10000,48))].mean(axis=1)
        s["paired_accuracy_delta_95_pp"]=(100*np.quantile(boot,[.025,.975])).tolist()
    atomic(out/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,by_panel=summaries,
        live_first_paired_batch=live_summaries,other_archived_policies=comparators,paired=paired,
        scope="Two distinct 48-question development complements. The 192 evaluations reconstruct early native prefixes and measure actual numeric and letter readouts. End-to-end timing is reported only for the 32 physical decisions (first eight distinct questions per panel, both seeds). Other policies and Original70 were run in earlier sessions. No formal reserve evaluated."))
    print(summaries,live_summaries)


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
