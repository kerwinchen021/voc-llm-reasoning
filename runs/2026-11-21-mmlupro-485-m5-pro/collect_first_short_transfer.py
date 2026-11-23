"""Attach a first 96-token short action to two 32-question MMLU development cohorts."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from arc_short_vote_development import draw_group, SEEDS
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,binding=inputs(root,model)
    backend,_,_=v60.gate.backend_for(REG,plan)
    out=root/"first-short-transfer-development";out.mkdir(exist_ok=True)
    p0=root/PANELS[1]/"metal/FIRST_STATE_READOUT.json";prior=read(p0)
    manifests={};plans={};sources={};banks={}
    for section,folder in zip(("old","fresh"), PANELS,strict=True):
        base=root/folder
        roster=base/"cohort.jsonl";manifest=base/"metal/manifest.json"
        sources[section]=dict(roster=portable_voc.hash_file(roster),manifest=portable_voc.hash_file(manifest))
        assert sources[section]==dict(roster=prior[section]["roster_sha256"],manifest=prior[section]["manifest_sha256"])
        m=read(manifest);assert m["status"]=="complete"
        manifests[section]=m
        batches={f.rsplit("-",1)[0] for f in m["receipts"]}
        plans[section]=sorted(sorted(batches,key=lambda name:sha256(("first-short-32-v1/"+section+"/"+name).encode()).digest())[:4])
        data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
        banks[section]={p.id:p for p in data}
    assert set(banks["old"]).isdisjoint(banks["fresh"])
    reg=out/"REGISTRATION.json"
    design=dict(sha=portable_voc.hash_file(Path(__file__)),model=binding["files"],q=q.sha256,
                action_sha=portable_voc.hash_file(Path(draw_group.__code__.co_filename)),sources=sources,plans=plans,
                seeds=list(SEEDS),scope="Use 4 of the 12 archived batches in each development panel by a question/outcome-independent hash before sampling. Physically run only the first short draw at cap 96 with original voting salt, same batch members and order as original archived control. No new official holdout or 128 training questions.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    digest=portable_voc.hash_file(reg);summary={};receipts={}
    for section,folder in zip(("old","fresh"),PANELS,strict=True):
        results={s:Counter() for s in SEEDS};directory=out/section;directory.mkdir(exist_ok=True)
        hashes={};seen=set()
        for prefix in plans[section]:
            for seed in SEEDS:
                name=f"{prefix}-{seed}.json";path=root/folder/"metal/batches"/name; file=directory/name
                b=checked_batch(path,manifests[section]["receipts"][name])
                ids=b["ids"];assert len(ids)==8 and b["seed"]==seed
                pairs=[(banks[section][i],seed) for i in ids]
                if not file.exists():
                    start=perf_counter();draws=draw_group(backend,v60.short,pairs,0)
                    elapsed=perf_counter()-start
                    atomic(file,dict(registration=digest,ids=ids,seed=seed,draws=draws,seconds=elapsed,
                                     original_sha=manifests[section]["receipts"][name]))
                raw=read(file);assert (raw["registration"],raw["ids"],raw["seed"],raw["original_sha"])==(digest,ids,seed,portable_voc.hash_file(path))
                stat=results[seed];a=b["arms"]["original70"]
                stat.update(seconds=raw["seconds"],control_seconds=a["seconds"])
                for (p,s),draw,ctrl in zip(pairs,raw["draws"],a["rows"],strict=True):
                    assert p.id==draw["id"]==ctrl["problem_id"] and s==ctrl["seed"] and (p.id,s) not in seen
                    seen.add((p.id,s));rr=draw["readout"] or {}
                    assert draw["gen"]==len(draw["draft_ids"])+rr.get("generated",0) and draw["sub"]==draw["prompt_tokens"]+rr.get("submitted",0)
                    hit=grade_answer(r"\boxed{"+draw["value"]+"}",p.answer,p.grader).correct
                    stat.update(n=1,correct=int(hit),generated=draw["gen"],total=draw["gen"]+draw["sub"],control_correct=int(ctrl["correct"]),
                                control_generated=ctrl["output_tokens"],control_total=ctrl["output_tokens"]+ctrl["input_tokens_submitted"])
                hashes[name]=portable_voc.hash_file(file)
        summary[section]=results;receipts[section]=hashes
        print(section, results,flush=True)
    atomic(out/"AUDIT.json",dict(independent=False,registration=digest,receipts=receipts,by_panel=summary,
               scope="Two exposed MMLU panels of 32 questions. Short-action and archived Original70 times recorded in separate M5 Pro sessions and include all action subrequests."))


if __name__=="__main__":run(*(Path(x).resolve() for x in sys.argv[1:]))
