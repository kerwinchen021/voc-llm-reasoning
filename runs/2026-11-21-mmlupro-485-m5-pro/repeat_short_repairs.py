"""Repeat only the continuation from an identical, saved ARC development draft."""
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import prepare,repair
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
import portable_voc

HASH=portable_voc.hash_file


class RepeatBackend:
    def __init__(self,backend,repeat):
        self.backend=backend
        self.repeat=repeat
        self.calls={}

    def __getattr__(self,name):
        return getattr(self.backend,name)

    def generate_to_box(self,requests):
        changed=[]
        for prompt,cap,origin,config in requests:
            seed=derived_seed(origin,"voc-same-draft-repair-v1",str(self.repeat))
            assert origin not in self.calls and seed!=origin and cap==96 and config.temperature==.6
            fingerprint=sha256(np.asarray(prompt,dtype="<i4").tobytes()).hexdigest()
            self.calls[origin]=(seed,fingerprint)
            changed.append((prompt,cap,seed,config))
        return self.backend.generate_to_box(changed)


def new_sample(b,short,batch,repeat):
    proxy=RepeatBackend(b,repeat)
    result=repair(proxy,short,batch)
    for row in result["rows"]:
        r=row["repair"]
        if r is None:continue
        origin=r["seed"];seed,prompt_hash=proxy.calls.pop(origin)
        r.update(seed=seed,original_repair_seed=origin,prompt_sha256=prompt_hash)
    assert not proxy.calls
    return result


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,binding=inputs(root,model)
    groups,sources=prepare(root);base=root/"first-short-repair-development";audit=read(base/"AUDIT.json")
    prev=read(base/"REGISTRATION.json")
    assert prev["prior"]==sources and prev["q"]==q.sha256 and prev["model"]==binding["files"]
    assert prev["runner"]==HASH(Path(repair.__code__.co_filename))
    out=root/"same-draft-repair-repeats-development";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json";seal=dict(model=prev["model"],q=q.sha256,previous=HASH(base/"AUDIT.json"),
        original_repair_code=prev["runner"],runner=HASH(Path(__file__)),repeats=[0,1,2,3],panels=["ARC-Challenge","ARC-Easy"],
        scope="Take every ARC train first draft from the two registered parent seeds. Reuse original repair as replicate zero. Vary only its continuation seed in three new 96-token samples, same prompt, temperature, members and order. No repeats of Original70 or first generation. Measure training costs separately from the one-repair deployment estimate.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    digest=HASH(reg);backend=None;all_states=[];receipts={};billing=Counter()
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for panel in seal["panels"]:
            folder=out/panel;folder.mkdir(exist_ok=True)
            for name,batch in sorted(groups[panel].items()):
                original=checked_batch(base/panel/name,audit["receipts"][panel][name])
                draws=[original];hashes=[]
                for j in (1,2,3):
                    file=folder/(name[:-5]+f"-r{j}.json")
                    if not file.exists():
                        if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                        raw=new_sample(backend,v60.short,batch,j)
                        atomic(file,dict(registration=digest,original_sha=audit["receipts"][panel][name],**raw))
                    raw=read(file);assert raw["registration"]==digest and raw["original_sha"]==audit["receipts"][panel][name]
                    draws.append(raw);hashes.append(HASH(file));billing.update(seconds=raw["seconds"])
                receipts[panel+"/"+name]=hashes
                for (p,d,c),*rr in zip(batch,*(a["rows"] for a in draws),strict=True):
                    key=p["id"],c["seed"]
                    assert all((r["id"],r["seed"],r["first"])==(*key,d["value"]) for r in rr)
                    def hit(value):return int(grade_answer(r"\boxed{"+value+"}",p["answer"],p["grader"]).correct)
                    first=hit(d["value"]);values=[]
                    eligible=d["readout"] is not None;fingerprints=set();seeds=set()
                    for j,item in enumerate(rr):
                        a=item["repair"];assert (a is not None)==eligible
                        if a:
                            origin=derived_seed(c["seed"],p["id"],"voc-first-short-repair-v1")
                            assert a["seed"]==(origin if j==0 else derived_seed(origin,"voc-same-draft-repair-v1",str(j)))
                            ro=a["readout"] or {}
                            assert a["gen"]==len(a["ids"])+ro.get("generated",0) and a["sub"]==a["prompt_len"]+ro.get("submitted",0)
                            assert a["prompt_len"]==rr[0]["repair"]["prompt_len"] and a["seed"] not in seeds
                            seeds.add(a["seed"])
                            if j:
                                fingerprints.add(a["prompt_sha256"])
                                billing.update(calls=1,generated=a["gen"],submitted=a["sub"])
                        values.append([hit(a["value"]),a["gen"],a["sub"]] if a else [first,0,0])
                    if eligible:assert len(fingerprints)==1 and len(seeds)==4
                    all_states.append(dict(id=key[0],seed=key[1],panel=panel,eligible=eligible,
                        first=[first,d["gen"],d["sub"]],original=[int(c["correct"]),c["output_tokens"],c["input_tokens_submitted"]],repair=values))
                print(panel,name,flush=True)
        assert len(all_states)==len({(r["id"],r["seed"]) for r in all_states})==60
        eligible=[r for r in all_states if r["eligible"]];assert billing["calls"]==3*len(eligible)
        atomic(out/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,states=all_states,
            eligible=len(eligible),new_training_cost=billing,mixed_correctness=sum(0<sum(x[0] for x in r["repair"])<4 for r in eligible)))
        print(len(eligible),billing)


if __name__=="__main__":run(*(Path(s).resolve() for s in sys.argv[1:]))
