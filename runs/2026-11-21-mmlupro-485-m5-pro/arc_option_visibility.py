"""Match the first stochastic short draw, varying only visibility of numeric options."""
from collections import Counter
from dataclasses import replace
import fcntl
from pathlib import Path
import sys
from time import perf_counter

from arc_short_vote_development import CAP,TEMP,SEEDS
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_blind_restart import PROMPT
from mmlupro_bounded_correction import proposal
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
import portable_voc


def collect(backend,short,problems,seed):
    settings=replace(backend.sampling,temperature=TEMP)
    requests=[]
    for p in problems:
        offered=options(p.question)
        text=stem(p.question)+"\nThe numerical choices are "+", ".join(offered)+".\n\n"+PROMPT
        requests.append((backend.prepare_control(text),CAP,derived_seed(seed,p.id,"voc-arc-short-vote-v1-0"),settings))
    draws=backend.generate_to_box(requests);result=[]
    for p,req,draw in zip(problems,requests,draws,strict=True):
        offered=options(p.question)
        direct=proposal(short.complete_box(draw.text) or "",offered);score=None
        if direct is None:
            tail=draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
            cue="\n\nThe numerical choices are "+", ".join(offered)+". Select the value best supported by the calculation. Final answer: "+r"\boxed{"
            score=readout(backend,scorer_for(backend),req[0]+tail+backend.encode(cue),[backend.encode(v+"}") for v in offered],offered)
            direct=offered[score["choice"]]
        result.append(dict(id=p.id,draw_seed=req[2],value=direct,correct=int(short.score(p,r"\boxed{"+direct+"}")),
                           draft_ids=draw.token_ids,draft=draw.text,finish=draw.finish_reason,readout=score,
                           prompt_count=len(req[0]),generated=len(draw.token_ids)+(score["generated"] if score else 0),
                           submitted=len(req[0])+(score["submitted"] if score else 0)))
    return result


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    data_dir=root/"arc-author-train-numeric-development";study=root/"arc-short-vote-development";out=root/"arc-option-visibility-development"
    audit=read(data_dir/"AUDIT.json");prev=read(study/"AUDIT.json");seal=read(study/"REGISTRATION.json")
    assert prev["receipts"]==read(study/"manifest.json")["receipts"] and prev["registration_sha256"]==portable_voc.hash_file(study/"REGISTRATION.json")
    q,plan,_,_,binding=inputs(root,model)
    assert q.sha256==seal["q"] and binding["files"]==seal["model"]
    out.mkdir(exist_ok=True);batch_dir=out/"batches";batch_dir.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json"
    plan2=dict(runner_sha256=portable_voc.hash_file(Path(__file__)),reference_sha256=portable_voc.hash_file(study/"AUDIT.json"),
               source_sha256=portable_voc.hash_file(data_dir/"AUDIT.json"),cap=CAP,temp=TEMP,
               design="Expose the list of numerical options in the first pass. Same first draw seed, 96-token cap, sampling, batch, stop and post-draft readout as recorded hidden first pass. Exposed development cohort.")
    if reg.exists():assert read(reg)==plan2
    else:atomic(reg,plan2)
    backend,_,_=v60.gate.backend_for(REG,plan);metrics={};hashes={}
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for group,ds in audit["panels"].items():
            f=data_dir/ds["file"];assert portable_voc.hash_file(f)==seal["cohorts"][group]
            problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(f)))
            m={};metrics[group]=m
            for i in range(0,len(problems),8):
                batch=problems[i:i+8]
                for seed in SEEDS:
                    name=f"{group}-{i//8:03d}-{seed}.json"
                    old=checked_batch(study/"batches"/name,prev["receipts"][name])
                    file=batch_dir/name
                    if not file.is_file():
                        clock=perf_counter();rows=collect(backend,v60.short,batch,seed);seconds=perf_counter()-clock
                        atomic(file,dict(rows=rows,seconds=seconds,registration=portable_voc.hash_file(reg)))
                    block=read(file);assert block["registration"]==portable_voc.hash_file(reg)
                    hashes[name]=portable_voc.hash_file(file)
                    s=m.setdefault(str(seed),Counter())
                    for p,visible,hidden,ref in zip(batch,block["rows"],old["arms"]["vote"]["rows"],old["arms"]["original70"]["rows"],strict=True):
                        orig=hidden["draws"][0]
                        assert p.id==visible["id"]==orig["id"]==ref["problem_id"] and visible["draw_seed"]==orig["draw_seed"]
                        hit=int(v60.short.score(p,r"\boxed{"+visible["value"]+"}"));assert hit==visible["correct"]
                        hidden_hit=int(v60.short.score(p,r"\boxed{"+orig["value"]+"}"))
                        assert visible["generated"]==len(visible["draft_ids"])+(visible["readout"]["generated"] if visible["readout"] else 0)
                        assert visible["submitted"]==visible["prompt_count"]+(visible["readout"]["submitted"] if visible["readout"] else 0)
                        s.update(n=1,correct=hit,hidden_correct=hidden_hit,control_correct=ref["correct"],generated=visible["generated"],
                                 total=visible["generated"]+visible["submitted"],control_gen=ref["output_tokens"],
                                 control_total=ref["output_tokens"]+ref["input_tokens_submitted"],hidden_gen=orig["gen"],hidden_total=orig["gen"]+orig["sub"],
                                 fixes=int(hit>hidden_hit),losses=int(hit<hidden_hit))
                    s.update(seconds=block["seconds"],control_seconds=old["arms"]["original70"]["seconds"])
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=metrics,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
         timing="Full run of visible 96-token branch and grading. Original70 timings are the preceding matched-question session. No separately measured first-hidden-draw wall time."))
    print(metrics,flush=True)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
