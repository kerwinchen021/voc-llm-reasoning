"""Run paired Original70 and adaptive independent short draws on the ARC training panel."""
from collections import Counter
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_blind_restart import PROMPT
from mmlupro_bounded_correction import proposal
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
import portable_voc

CAP=96
TEMP=.6
SEEDS=(103303,103307)


def draw_group(backend,short,pairs,ordinal):
    settings=replace(backend.sampling,temperature=TEMP)
    prompts=[backend.prepare_control(stem(problem.question)+"\n\n"+PROMPT) for problem,_ in pairs]
    rng=[derived_seed(seed,p.id,f"voc-arc-short-vote-v1-{ordinal}") for p,seed in pairs]
    requests=[(prompt,CAP,seed,settings) for prompt,seed in zip(prompts,rng,strict=True)]
    draws=backend.generate_to_box(requests)
    result=[]
    for (problem,_),prompt,gen,seed in zip(pairs,prompts,draws,rng,strict=True):
        values=options(problem.question)
        direct=proposal(short.complete_box(gen.text) or "",values)
        score=None
        if direct is None:
            tail=gen.token_ids[:-1] if gen.finish_reason=="eos" else gen.token_ids
            cue="\n\nThe numerical choices are "+", ".join(values)+". Select the value best supported by the calculation. Final answer: "+r"\boxed{"
            score=readout(backend,scorer_for(backend),prompt+tail+backend.encode(cue),[backend.encode(v+"}") for v in values],values)
            direct=values[score["choice"]]
        result.append(dict(id=problem.id,draw_seed=seed,value=direct,draft=gen.text,draft_ids=gen.token_ids,
                           finish=gen.finish_reason,prompt_tokens=len(prompt),readout=score,
                           gen=len(gen.token_ids)+(score["generated"] if score else 0),
                           sub=len(prompt)+(score["submitted"] if score else 0)))
    return result


def vote(backend,q,v60,pairs):
    started=perf_counter()
    first=draw_group(backend,v60.short,pairs,0);second=draw_group(backend,v60.short,pairs,1)
    samples=[[a,b] for a,b in zip(first,second,strict=True)]
    split=[i for i,(a,b) in enumerate(samples) if a["value"]!=b["value"]]
    if split:
        extra=draw_group(backend,v60.short,[pairs[i] for i in split],2)
        for i,r in zip(split,extra,strict=True):samples[i].append(r)
    tie=[];answers={}
    for i,draws in enumerate(samples):
        value,n=Counter(d["value"] for d in draws).most_common(1)[0]
        if n>1:answers[i]=r"\boxed{"+value+"}"
        else:tie.append(i)
    fallback=baseline(backend,q,v60,[pairs[i] for i in tie]) if tie else None
    if fallback:
        for i,r in zip(tie,fallback["rows"],strict=True):
            assert r["problem_id"]==pairs[i][0].id
            answers[i]=(r["raw"].get("answer") or {}).get("text","")
    rows=[dict(id=p.id,seed=s,answer=answers[i],correct=int(v60.short.score(p,answers[i])),
               action="original_tiebreak" if i in tie else "short_majority",draws=samples[i]) for i,(p,s) in enumerate(pairs)]
    return dict(rows=rows,fallback=fallback,generated=sum(d["gen"] for ds in samples for d in ds)+(fallback["generated"] if fallback else 0),
                submitted=sum(d["sub"] for ds in samples for d in ds)+(fallback["submitted"] if fallback else 0),seconds=perf_counter()-started)


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    study=root/"arc-author-train-numeric-development";src=study/"AUDIT.json";audit=read(src)
    q,plan,_,_,binding=inputs(root,model)
    out=root/"arc-short-vote-development";out.mkdir(exist_ok=True)
    batches=out/"batches";batches.mkdir(exist_ok=True)
    seal=dict(source_sha256=portable_voc.hash_file(src),model=binding["files"],q=q.sha256,seeds=list(SEEDS),
              max_short_tokens=CAP,temperature=TEMP,prompt=PROMPT,runner_sha256=portable_voc.hash_file(Path(__file__)),
              development_only=True,rule="Two fresh seeded short calculations with choices hidden. If they disagree take a third. If all differ run Original70 on that subbatch. Score and bill every attempted branch.",
              cohorts={k:v["roster_sha256"] for k,v in audit["panels"].items()},batch_size=8,
              primary="Report ARC-Challenge and ARC-Easy separately per seed. Both +0.10pp and >=50% fewer generated. Full submitted and generated tokens and actual matched batch times. Local shared host.")
    reg=out/"REGISTRATION.json"
    if reg.is_file():assert read(reg)==seal
    else:atomic(reg,seal)
    backend,_,_=v60.gate.backend_for(REG,plan)
    hashes={};results={}
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for panel,source in audit["panels"].items():
            cohort=study/source["file"];assert portable_voc.hash_file(cohort)==source["roster_sha256"]
            data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(cohort)))
            bank={p.id:p for p in data}
            assert len(bank)==len(data)==source["n"] and all(k.startswith("arc:"+panel+":train:") for k in bank)
            metrics={};results[panel]=metrics
            for offset in range(0,len(data),8):
                for j,seed in enumerate(SEEDS):
                    orig,cand=metrics.setdefault(str(seed),[Counter(),Counter()])
                    seq=offset//8
                    pairs=[(p,seed) for p in data[offset:offset+8]];ids=[p.id for p,_ in pairs]
                    name=f"{panel}-{seq:03d}-{seed}.json";file=batches/name
                    order=["original70","vote"] if (seq+j)%2==0 else ["vote","original70"]
                    if not file.exists():
                        arms={}
                        for tag in order:
                            arms[tag]=baseline(backend,q,v60,pairs) if tag=="original70" else vote(backend,q,v60,pairs)
                        atomic(file,dict(registration=portable_voc.hash_file(reg),ids=ids,seed=seed,arms=arms,order=order))
                    receipt=read(file)
                    assert (receipt["ids"],receipt["seed"],receipt["order"],receipt["registration"])==(ids,seed,order,portable_voc.hash_file(reg))
                    for tag,summary in (("original70",orig),("vote",cand)):
                        arm=receipt["arms"][tag]
                        hits,cost,_,_=check_arm(arm,ids,seed,tag,bank,parent.regrade)
                        summary.update(n=len(ids),correct=sum(hits),**cost)
                        if tag=="vote":
                            f=arm["fallback"]
                            tied=[r["id"] for r in arm["rows"] if r["action"]=="original_tiebreak"]
                            if tied:check_arm(f,tied,seed,"original70",bank,parent.regrade)
                            assert bool(tied)==bool(f)
                            for r in arm["rows"]:
                                counts=Counter(d["value"] for d in r["draws"])
                                assert len({d["draw_seed"] for d in r["draws"]})==len(r["draws"])
                                assert len(r["draws"])==(2 if len(counts)==1 else 3)
                                assert (r["id"] in tied)==(len(counts)==3)
                                if r["id"] not in tied:assert r["answer"]==r"\boxed{"+counts.most_common(1)[0][0]+"}"
                            summary.update(agreed_first_two=sum(len(r["draws"])==2 for r in arm["rows"]),tiebreaks=len(tied))
                            for short,long in (("gen","generated"),("sub","submitted")):
                                assert arm[long]==sum(d[short] for r in arm["rows"] for d in r["draws"])+(f[long] if f else 0)
                    hashes[name]=portable_voc.hash_file(file)
                    atomic(out/"manifest.json",dict(status="running",receipts=hashes))
                    print(name,flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=results,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
                                order="Each array is [Original70, short vote]. Wall time excludes model loading; same machine and batch orders alternate.",wall_scope="Matched local shared-host wall time."))
    atomic(out/"manifest.json",dict(status="complete",receipts=hashes))


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
