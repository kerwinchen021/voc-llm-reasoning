"""Continue a capped hidden short draft before buying its first option readout."""
from collections import Counter
from dataclasses import replace
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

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


def binding(batch):
    import json
    descriptions=[(q["id"],q["question"],d,c["seed"]) for q,d,c in batch]
    return sha256(json.dumps(descriptions,sort_keys=True).encode()).hexdigest()


def collect(b, short, batch):
    start=perf_counter()
    pending=[]; requests=[]
    for i,(q,d,c) in enumerate(batch):
        if d["finish"]!="length":continue
        assert d["readout"] is not None and len(d["draft_ids"])==CAP
        prompt=b.prepare_control(stem(q["question"])+"\n\n"+PROMPT)
        assert len(prompt)==d["prompt_tokens"]
        assert d["draw_seed"]==derived_seed(c["seed"],q["id"],"voc-arc-short-vote-v1-0")
        prefix=prompt+d["draft_ids"]
        seed=derived_seed(c["seed"],q["id"],"voc-continue-short-v1")
        requests.append((prefix,CAP,seed,replace(b.sampling,temperature=TEMP)))
        pending.append(i)
    completions=b.generate_to_box(requests) if requests else []
    results=[]
    for i,req,z in zip(pending,requests,completions,strict=True):
        q,d,c=batch[i]
        tail=z.token_ids[:-1] if z.finish_reason=="eos" else z.token_ids
        text=b.tokenizer.decode(d["draft_ids"]+tail,skip_special_tokens=True)
        offered=options(q["question"])
        answer=proposal(short.complete_box(text) or "",offered)
        ro=None
        if answer is None:
            cue="\n\nThe numerical choices are "+", ".join(offered)+". Select the value best supported by the calculation. Final answer: "+r"\boxed{"
            ro=readout(b,scorer_for(b),req[0]+tail+b.encode(cue),[b.encode(v+"}") for v in offered],offered)
            answer=offered[ro["choice"]]
        results.append(dict(id=q["id"],parent_seed=c["seed"],seed=req[2],prefix_len=len(req[0]),
                            prefix_sha256=sha256(np.asarray(req[0],dtype="<i4").tobytes()).hexdigest(),
                            tail_ids=z.token_ids,finish=z.finish_reason,text=text,readout=ro,value=answer))
    return dict(rows=results,seconds=perf_counter()-start)


def values(q,d,c,a):
    def grade(v):
        return int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct)
    init=np.array([grade(d["value"]),d["gen"],d["gen"]+d["sub"]])
    ctrl=np.array([int(c["correct"]),c["output_tokens"],c["output_tokens"]+c["input_tokens_submitted"]])
    assert (a is not None)==(d["finish"]=="length")
    if a is None:return init,init.copy(),ctrl
    ro=a["readout"] or {}
    g=len(a["tail_ids"])+ro.get("generated",0);sub=a["prefix_len"]+ro.get("submitted",0)
    assert d["gen"]==len(d["draft_ids"])+d["readout"]["generated"]
    assert a["prefix_len"]==d["prompt_tokens"]+len(d["draft_ids"])
    assert a["seed"]==derived_seed(c["seed"],q["id"],"voc-continue-short-v1") and a["parent_seed"]==c["seed"]
    gen=len(d["draft_ids"])+g
    return init,np.array([grade(a["value"]),gen,gen+d["prompt_tokens"]+sub]),ctrl


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,model=inputs(root,portable_voc.MODEL.parent)
    groups,sources=prepare(root)
    dest=root/"short-draft-continuation-development"
    dest.mkdir(exist_ok=True)
    lock=(dest/"worker.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selected={}
    for group,batches in groups.items():
        names=sorted(batches)
        if group in ("old","fresh"):
            prefixes={s.rsplit("-",1)[0] for s in names}
            chosen=min(prefixes,key=lambda f:sha256(f"extend-short-v1/{group}/{f}".encode()).digest())
            names=[s for s in names if s.rsplit("-",1)[0]==chosen]
        selected[group]=names
    reg=dest/"REGISTRATION.json"
    design=dict(sources=sources,selected=selected,runner=hash_file(Path(__file__)),model=model["files"],q=q.sha256,
        cap=CAP,temperature=TEMP,seeds=[103303,103307],
        scope="Development only. All ARC train 30, one hash-selected historical batch from each 32-question MMLU development group. If a first short draw hits its token limit, buy 96 more tokens on identical original prompt and saved draft ids before any option readout. Re-submit the full prefix; charge every subsequent sampled token and forced readout. Other states retain original answer and bill. Reuse archived original control. Report per panel and seed.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    digest=hash_file(reg);receipts={};out={};seconds=0.;backend=None
    for group,files in selected.items():
        folder=dest/group;folder.mkdir(exist_ok=True)
        for name in files:
            batch=groups[group][name]
            path=folder/name;parent=binding(batch)
            if not path.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                atomic(path,dict(registration=digest,source=parent,**collect(backend,v60.short,batch)))
            b=read(path);assert b["registration"]==digest and b["source"]==parent
            receipts[group+"/"+name]=hash_file(path);seconds+=b["seconds"]
            lookup={r["id"]:r for r in b["rows"]};assert len(lookup)==len(b["rows"])
            for row,d,c in batch:
                a=lookup.pop(row["id"],None);i,v,ctrl=values(row,d,c,a)
                s=out.setdefault(group+"/"+str(c["seed"]),Counter())
                s.update(n=1,continued=int(a is not None),fixed=int(v[0]>i[0]),lost=int(v[0]<i[0]))
                for label,val in (("first",i),("continued",v),("control",ctrl)):
                    for field,x in zip(("correct","gen","total"),val,strict=True):s[label+"_"+field]+=int(x)
            assert not lookup
            print(group,name,flush=True)
    atomic(dest/"AUDIT.json",dict(registration=digest,receipts=receipts,independent=False,
          continuation_component_seconds=seconds,by_panel=out,scope=design["scope"]))
    for p,s in out.items():print(p,s["first_correct"],s["continued_correct"],s["control_correct"],s["continued_gen"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
