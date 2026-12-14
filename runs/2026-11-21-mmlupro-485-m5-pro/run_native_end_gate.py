"""Physically run the calibrated native end-token gate and meter its numeric readout."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import mlx.core as mx
from mlx_lm.generate import BatchGenerator,StopSequences

from calibrate_native_end_gap import MINIMUM,CAP
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
import portable_voc


def gate_sampler(ordinary,end,threshold,trace):
    def sample(logits):
        candidate=ordinary(logits)
        picked=mx.take_along_axis(logits,candidate[...,None],axis=-1)[...,0]
        gap=picked.astype(mx.float32)-logits[...,end].astype(mx.float32)
        step=len(trace)
        trace.append((candidate,gap))
        return mx.where(gap<=threshold,end,candidate) if step>=MINIMUM else candidate
    return sample


def collect(backend,short,pairs,threshold):
    from voc_controller.state import State
    started=perf_counter()
    prompts=[backend.prepare(p.question) for p,_ in pairs]
    traces=[[] for _ in pairs]
    original_sampler=backend.generate_many.__globals__["sampler"]
    samplers=[gate_sampler(original_sampler(derived_seed(seed,p.id,"checkpoint"),backend.sampling),
                           backend.think_end,threshold,trace) for (p,seed),trace in zip(pairs,traces,strict=True)]
    generator=BatchGenerator(backend.model,completion_batch_size=16,prefill_batch_size=min(8,len(pairs)))
    try:
        uids=generator.insert(prompts,max_tokens=[CAP]*len(pairs),samplers=samplers,
            stop_sequences=[StopSequences([[t] for t in list(backend.eos_ids)+[backend.think_end]]) for _ in pairs])
        tokens={u:[] for u in uids};finish={}
        while len(finish)<len(pairs):
            replies=generator.next_generated()
            if not replies:raise RuntimeError("Sequence missing from MLX batch")
            for reply in replies:
                tokens[reply.uid].append(reply.token)
                if reply.finish_reason:finish[reply.uid]=reply.finish_reason
        mx.synchronize(generator.stream)
    finally:generator.close()
    rows=[]
    for uid,prompt,trace,(p,seed) in zip(uids,prompts,traces,pairs,strict=True):
        ids=tokens[uid];last=ids[-1]
        reason="think_end" if last==backend.think_end else "length" if finish[uid]=="length" else "eos"
        original,gap=trace[len(ids)-1]
        original=int(original.item());gap=float(gap.item())
        forced=(last!=original)
        if forced:assert reason=="think_end" and len(ids)>MINIMUM and gap<=threshold
        assert reason!="eos" and 0<len(ids)<=CAP
        state=State(p.id,p.question,tuple(prompt),tuple(ids),backend.tokenizer.decode(ids,skip_special_tokens=True),reason,4608,seed,0.)
        offered=options(p.question)
        context=short.complete_state_input(backend,state)+backend.encode("\n\nFinal answer: "+r"\boxed{")
        r=readout(backend,scorer_for(backend),context,[backend.encode(v+"}") for v in offered],offered)
        answer=r"\boxed{"+offered[r["choice"]]+"}"
        rows.append(dict(id=p.id,seed=seed,answer=answer,correct=int(short.score(p,answer)),state=state.to_dict(),
                         length=len(ids),forced=forced,gap=gap,ordinary_token=original,readout=r,
                         gen=len(ids)+r["generated"],sub=len(prompt)+r["submitted"]))
    return dict(rows=rows,seconds=perf_counter()-started)


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    out=root/"native-thinking-end-development";cal=out/"CALIBRATION.json";fit=read(cal)
    baseline=root/"arc-short-vote-development";reference=read(baseline/"AUDIT.json")
    experiment=root/"arc-contiguous-development";fixed=read(experiment/"AUDIT.json")
    ds=root/"arc-author-train-numeric-development";data=read(ds/"AUDIT.json")
    batches=out/"batches";batches.mkdir(exist_ok=True)
    _,plan,_,_,binding=inputs(root,model);assert binding["files"]==fit["model"]
    seal=dict(runner_sha256=portable_voc.hash_file(Path(__file__)),calibration_sha256=portable_voc.hash_file(cal),
              original_sha256=portable_voc.hash_file(baseline/"AUDIT.json"),fixed_sha256=portable_voc.hash_file(experiment/"AUDIT.json"),
              source_sha256=portable_voc.hash_file(ds/"AUDIT.json"),threshold=fit["threshold"],seeds=[103303,103307],
              scope="Transfer the single length-calibrated MMLU threshold to both ARC train sources. Full native sequence generation and option readout; no teacher-forced deployment or correctness-based tuning.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    backend,_,_=v60.gate.backend_for(REG,plan);result={};hashes={}
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for group,src in data["panels"].items():
            f=ds/src["file"];assert portable_voc.hash_file(f)==src["roster_sha256"]
            problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(f)))
            by_seed={};result[group]=by_seed
            for i in range(0,len(problems),8):
                for seed in seal["seeds"]:
                    pairs=[(p,seed) for p in problems[i:i+8]];name=f"{group}-{i//8:03d}-{seed}.json"
                    orig=checked_batch(baseline/"batches"/name,reference["receipts"][name])["arms"]["original70"]
                    ctrl=checked_batch(experiment/"batches"/name,fixed["receipts"][name])
                    file=batches/name
                    if not file.exists():atomic(file,dict(collect(backend,v60.short,pairs,seal["threshold"]),registration=portable_voc.hash_file(reg)))
                    b=read(file);assert b["registration"]==portable_voc.hash_file(reg);hashes[name]=portable_voc.hash_file(file)
                    s=by_seed.setdefault(str(seed),Counter())
                    for (p,_),row,prior,comparison in zip(pairs,b["rows"],orig["rows"],ctrl["rows"],strict=True):
                        assert row["id"]==p.id==prior["problem_id"]==comparison["id"] and row["seed"]==seed
                        assert row["correct"]==int(v60.short.score(p,row["answer"]))
                        source=prior["original_state"]["reasoning"];actual=row["state"]["reasoning"]
                        original_prefix=actual[:-1] if row["forced"] else actual
                        s.update(n=1,correct=row["correct"],gen=row["gen"],total=row["gen"]+row["sub"],forced=int(row["forced"]),
                                 prefix_matches=int(source[:len(original_prefix)]==original_prefix),reasoning=row["length"],
                                 control_correct=prior["correct"],control_gen=prior["output_tokens"],
                                 control_total=prior["output_tokens"]+prior["input_tokens_submitted"],
                                 fixed_correct=comparison["correct"],fixed_gen=comparison["gen"])
                    s.update(seconds=b["seconds"],control_seconds=orig["seconds"],fixed_seconds=ctrl["seconds"])
    atomic(out/"AUDIT.json",dict(independent=False,by_panel=result,receipts=hashes,registration_sha256=portable_voc.hash_file(reg),
        scope="Physical stop-gate and readout time. Prior same-question fixed-cap and Original70 comparison timings from separate sessions on this shared M5 Pro."))
    print(result,flush=True)


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
