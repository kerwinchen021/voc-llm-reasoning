"""Compare one native 192-token checkpoint with the paired adaptive two-draw study."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

from arc_short_vote_development import SEEDS
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def collect(backend,v60,pairs):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    meter=RequestLedger(backend)
    started=perf_counter()
    states=v60.checkpoint(meter,pairs,192)
    rows=[]
    for state,(p,seed) in zip(states,pairs,strict=True):
        values=options(p.question)
        ctx=v60.short.complete_state_input(backend,state)+backend.encode("\n\nFinal answer: "+r"\boxed{")
        r=readout(backend,scorer_for(backend),ctx,[backend.encode(v+"}") for v in values],values)
        answer=r"\boxed{"+values[r["choice"]]+"}"
        rows.append(dict(id=p.id,seed=seed,answer=answer,correct=int(v60.short.score(p,answer)),readout=r,
                         state=state.to_dict(),gen=len(state.reasoning)+r["generated"],sub=len(state.prompt)+r["submitted"]))
    elapsed=perf_counter()-started
    assert meter.generated+sum(r["readout"]["generated"] for r in rows)==sum(r["gen"] for r in rows)
    assert meter.submitted+sum(r["readout"]["submitted"] for r in rows)==sum(r["sub"] for r in rows)
    return dict(rows=rows,seconds=elapsed)


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    data_dir=root/"arc-author-train-numeric-development";study=root/"arc-short-vote-development"
    out=root/"arc-contiguous-development";out.mkdir(exist_ok=True);batches=out/"batches";batches.mkdir(exist_ok=True)
    ds=read(data_dir/"AUDIT.json");prev=read(study/"AUDIT.json");seal=read(study/"REGISTRATION.json")
    assert prev["registration_sha256"]==portable_voc.hash_file(study/"REGISTRATION.json")
    q,plan,_,_,binding=inputs(root,model)
    assert q.sha256==seal["q"] and binding["files"]==seal["model"]
    reg=out/"REGISTRATION.json"
    registration=dict(runner_sha256=portable_voc.hash_file(Path(__file__)),reference_sha256=portable_voc.hash_file(study/"AUDIT.json"),
        design="One standard native checkpoint capped at 192 then numeric readout. Compare with Original70 and short vote on the same ARC training questions. Compare actual token use; the 192 nominal cap matches only the first two short draft caps.",development=True)
    if reg.exists():assert read(reg)==registration
    else:atomic(reg,registration)
    backend,_,_=v60.gate.backend_for(REG,plan)
    stats={};hashes={}
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for group,src in ds["panels"].items():
            f=data_dir/src["file"];assert portable_voc.hash_file(f)==seal["cohorts"][group]
            problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(f)))
            m={};stats[group]=m
            for i in range(0,len(problems),8):
                for seed in SEEDS:
                    pairs=[(p,seed) for p in problems[i:i+8]];s=m.setdefault(str(seed),Counter())
                    name=f"{group}-{i//8:03d}-{seed}.json";file=batches/name
                    before=checked_batch(study/"batches"/name,prev["receipts"][name])
                    if not file.exists():atomic(file,dict(collect(backend,v60,pairs),registration=portable_voc.hash_file(reg)))
                    record=read(file);assert record["registration"]==portable_voc.hash_file(reg);hashes[name]=portable_voc.hash_file(file)
                    for (p,_),r,base,vote in zip(pairs,record["rows"],before["arms"]["original70"]["rows"],before["arms"]["vote"]["rows"],strict=True):
                        assert p.id==r["id"]==base["problem_id"] and r["seed"]==seed
                        assert int(v60.short.score(p,r["answer"]))==r["correct"]
                        nr=r["state"]["reasoning"];prior=base["original_state"]["reasoning"]
                        s.update(n=1,correct=r["correct"],gen=r["gen"],total=r["gen"]+r["sub"],control_correct=base["correct"],vote_correct=vote["correct"],
                                 fixes=int(r["correct"]>base["correct"]),losses=int(r["correct"]<base["correct"]),
                                 prefix_matches=int(nr==prior[:192]),control_gen=base["output_tokens"],
                                 control_total=base["output_tokens"]+base["input_tokens_submitted"])
                    s.update(seconds=record["seconds"],control_seconds=before["arms"]["original70"]["seconds"])
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=stats,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
        timing="Candidate was run end to end, Original70 and vote on identical question batches in preceding session."))
    print(stats)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
