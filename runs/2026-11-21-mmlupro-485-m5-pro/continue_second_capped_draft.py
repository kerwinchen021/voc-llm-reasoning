"""Measure a third 96-token segment only for development drafts that hit both caps."""
from collections import Counter
from dataclasses import replace
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from continue_capped_short_draft import binding, values
from arc_short_vote_development import CAP, TEMP, PROMPT
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_bounded_correction import proposal
from mmlupro_exact_correction import stem
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
import portable_voc


def collect(b,short,batch,previous):
    start=perf_counter();requests=[];eligible=[]
    for q,d,c in batch:
        a=previous.get(q["id"])
        if a is None or a["finish"]!="length":continue
        prompt=b.prepare_control(stem(q["question"])+"\n\n"+PROMPT)
        p=prompt+d["draft_ids"]
        assert sha256(np.asarray(p,dtype="<i4").tobytes()).hexdigest()==a["prefix_sha256"]
        assert len(a["tail_ids"])==CAP
        prefix=p+a["tail_ids"]
        seed=derived_seed(c["seed"],q["id"],"voc-continue-short-v2-segment3")
        requests.append((prefix,CAP,seed,replace(b.sampling,temperature=TEMP)))
        eligible.append((q,d,c,a))
    draws=b.generate_to_box(requests) if requests else []
    output=[]
    for (q,d,c,a),req,draw in zip(eligible,requests,draws,strict=True):
        offered=options(q["question"])
        tail=draw.token_ids[:-1] if draw.finish_reason=="eos" else draw.token_ids
        text=b.tokenizer.decode(d["draft_ids"]+a["tail_ids"]+tail,skip_special_tokens=True)
        answer=proposal(short.complete_box(text) or "",offered);ro=None
        if answer is None:
            cue="\n\nThe numerical choices are "+", ".join(offered)+". Select the value best supported by the calculation. Final answer: "+r"\boxed{"
            ro=readout(b,scorer_for(b),req[0]+tail+b.encode(cue),[b.encode(v+"}") for v in offered],offered)
            answer=offered[ro["choice"]]
        output.append(dict(id=q["id"],parent=c["seed"],seed=req[2],prefix_len=len(req[0]),tail_ids=draw.token_ids,
                           finish=draw.finish_reason,readout=ro,value=answer,text=text))
    return dict(seconds=perf_counter()-start,rows=output)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,model=inputs(root,portable_voc.MODEL.parent)
    groups,_=prepare(root)
    src=root/"short-draft-continuation-development";dest=src/"third-segment";dest.mkdir(exist_ok=True)
    lock=(dest/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=read(src/"AUDIT.json");old=checked_batch(src/"REGISTRATION.json",audit["registration"])
    reg=dest/"REGISTRATION.json";design=dict(source=hash_file(src/"AUDIT.json"),runner=hash_file(Path(__file__)),
        q=q.sha256,model=model["files"],scope="Same development groups and measured parent prefixes. When both prior segments finish at length, append exactly one final segment of up to 96 tokens. No intermediate option selection in this fixed policy. Charge repeated full prefixes, all three samples and final readout. Report change versus two segments and Original70.")
    if reg.is_file():assert read(reg)==design
    else:atomic(reg,design)
    digest=hash_file(reg);result={};hashes={};elapsed=0;backend=None
    for panel,files in old["selected"].items():
        (dest/panel).mkdir(exist_ok=True)
        for name in files:
            batch=groups[panel][name];rel=panel+"/"+name
            h=audit["receipts"][rel];parent=checked_batch(src/rel,h);assert parent["source"]==binding(batch)
            previous={a["id"]:a for a in parent["rows"]};path=dest/rel
            if not path.is_file():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                atomic(path,dict(registration=digest,source=h,**collect(backend,v60.short,batch,previous)))
            item=read(path);assert item["registration"]==digest and item["source"]==h
            hashes[rel]=hash_file(path);elapsed+=item["seconds"];lookup={v["id"]:v for v in item["rows"]}
            for question,d,c in batch:
                k=question["id"];a=previous.get(k);new=lookup.pop(k,None);_,second,ctrl=values(question,d,c,a)
                assert (new is not None)==(a is not None and a["finish"]=="length")
                v=second.copy()
                if new:
                    assert new["parent"]==c["seed"] and new["seed"]==derived_seed(c["seed"],k,"voc-continue-short-v2-segment3")
                    assert new["prefix_len"]==a["prefix_len"]+len(a["tail_ids"])
                    ro=new["readout"] or {}
                    gen=len(d["draft_ids"])+len(a["tail_ids"])+len(new["tail_ids"])+ro.get("generated",0)
                    submitted=d["prompt_tokens"]+a["prefix_len"]+new["prefix_len"]+ro.get("submitted",0)
                    ok=grade_answer(r"\boxed{"+new["value"]+"}",question["answer"],question["grader"]).correct
                    v=np.array([int(ok),gen,gen+submitted])
                s=result.setdefault(panel+"/"+str(c["seed"]),Counter())
                s.update(n=1,attempts=int(new is not None),fixes=int(v[0]>second[0]),lost=int(v[0]<second[0]))
                for label,itemv in (("two",second),("three",v),("control",ctrl)):
                    for field,value in zip(("correct","generated","total"),itemv,strict=True):s[label+"_"+field]+=int(value)
            assert not lookup
    atomic(dest/"AUDIT.json",dict(registration=digest,receipts=hashes,by_panel=result,seconds=elapsed,independent=False))
    for k,s in result.items():print(k,s["attempts"],s["two_correct"],s["three_correct"],s["control_correct"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
