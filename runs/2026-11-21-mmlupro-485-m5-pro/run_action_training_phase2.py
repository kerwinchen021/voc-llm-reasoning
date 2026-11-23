"""Apply the frozen short repair to phase-one first drafts, with separately metered costs."""
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

from mmlupro_blind_option_vectors import atomic
from mmlupro_fusion_replication_portable import load_package
from mmlupro_v60_submitted_audit import read
from run_short_draft_repair import repair
from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import ModelConfig
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed
import portable_voc

HASH=portable_voc.hash_file
PHASE_ONE_SUMS="153b09b15a6d06768a4f22314a626a37ff347db531ccc5abd7e768dc8bdfdf91"


def checked_source(package, phase1, smoke):
    audit=read(phase1/"AUDIT.json")
    m=read(phase1/"manifest.json")
    device="cpu" if smoke else "cuda"
    b=audit["binding"]
    assert m["status"]=="complete" and audit["receipts"]==m["receipts"] and b==m["binding"]
    assert audit["cpu_smoke"] is smoke and b["cpu_smoke"] is smoke and b["device"]==device
    assert b["q"]==portable_voc.Q_SHA and audit["arms"]==["original70","short_vote","visible96"]
    assert HASH(package/"SHA256SUMS")==PHASE_ONE_SUMS==b["sha256sums"]
    roster=package/"study"/("old-smoke.jsonl" if smoke else "cohort.jsonl")
    assert HASH(roster)==b["roster"]
    study=read(package/"study/AUDIT.json")
    if not smoke:assert study["development_only"] and study["roster_sha256"]==b["roster"]
    records=[json.loads(line) for line in roster.read_text().splitlines()]
    ids=[r["id"] for r in records]
    assert len(set(ids))==len(ids)==(1 if smoke else 128)
    seeds=study["seeds"][:1] if smoke else study["seeds"]
    plan={f"{j//8:03d}-{s}.json":(s,ids[j:j+8]) for j in range(0,len(ids),8) for s in seeds}
    assert set(audit["receipts"])==set(plan) and len(plan)==m["target"]
    # Validate all source batches before initializing a model or submitting work.
    for name,h in audit["receipts"].items():
        path=phase1/"batches"/name
        assert HASH(path)==h
        batch=read(path)
        assert batch["binding"]==b and (batch["seed"],batch["ids"])==plan[name]
    return audit,{r["id"]:r for r in records}


def first_drafts(batch, bank):
    votes=batch["arms"]["short_vote"]["rows"];ctrl=batch["arms"]["original70"]["rows"];rows=[]
    for k,v,c in zip(batch["ids"],votes,ctrl,strict=True):
        d=v["draws"][0];seed=batch["seed"]
        assert k==v["id"]==c["problem_id"]==d["id"] and v["seed"]==c["seed"]==seed
        assert d["draw_seed"]==derived_seed(seed,k,"voc-arc-short-vote-v1-0")
        rr=d["readout"] or {}
        assert d["gen"]==len(d["draft_ids"])+rr.get("generated",0)
        assert d["sub"]==d["prompt_tokens"]+rr.get("submitted",0)
        rows.append((bank[k],d,c))
    return rows


def account(batch, result):
    tally=Counter();assert result["seconds"]>=0
    for (q,first,c),r in zip(batch,result["rows"],strict=True):
        a=r["repair"]
        assert (q["id"],c["seed"],first["value"])==(r["id"],r["seed"],r["first"])
        assert (a is not None)==(first["readout"] is not None)
        value=first["value"];extra_gen=extra_sub=0
        if a is not None:
            rr=a["readout"] or {}
            assert a["seed"]==derived_seed(c["seed"],q["id"],"voc-first-short-repair-v1")
            assert a["gen"]==len(a["ids"])+rr.get("generated",0) and a["sub"]==a["prompt_len"]+rr.get("submitted",0)
            value=a["value"];extra_gen=a["gen"];extra_sub=a["sub"]
        def hit(v):return int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct)
        initial,final=hit(first["value"]),hit(value)
        tally.update(n=1,eligible=int(a is not None),first_correct=initial,correct=final,
            fixes=int(final>initial),losses=int(final<initial),first_generated=first["gen"],first_submitted=first["sub"],
            additional_generated=extra_gen,additional_submitted=extra_sub,generated=first["gen"]+extra_gen,
            total=first["gen"]+first["sub"]+extra_gen+extra_sub,
            control_correct=int(c["correct"]),control_generated=c["output_tokens"],control_total=c["output_tokens"]+c["input_tokens_submitted"])
    tally["additional_seconds"]=result["seconds"]
    return tally


def run(package,model,phase1,out,smoke):
    import torch
    from stochastic_voc import evidence_restart as v60
    assert out!=phase1 and not out.is_relative_to(phase1)
    audit,bank=checked_source(package,phase1,smoke)
    device="cpu" if smoke else "cuda"
    prepared,*_=load_package(package/"base",model)
    q,_,sampling,_,binding=prepared
    assert q.sha256==audit["binding"]["q"] and binding==audit["binding"]["runtime"]
    tag=dict(phase1_audit=HASH(phase1/"AUDIT.json"),phase1_binding=audit["binding"],runner=HASH(Path(__file__)),
             repair=HASH(Path(repair.__code__.co_filename)),addon=HASH(Path(__file__).with_name("PHASE2_SHA256SUMS")))
    hashes={};summary=defaultdict(Counter);backend=None
    directory=out/"batches";directory.mkdir(exist_ok=True,parents=True)
    manifest=out/"manifest.json"
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=read(manifest) if manifest.exists() else dict(binding=tag,receipts={})
        assert prior["binding"]==tag
        for name,h in prior["receipts"].items():
            assert name in audit["receipts"] and HASH(directory/name)==h
        for name,h in sorted(audit["receipts"].items()):
            source=phase1/"batches"/name;assert HASH(source)==h
            block=read(source);rows=first_drafts(block,bank);target=directory/name
            if not target.exists():
                if backend is None:
                    if smoke:torch.set_num_threads(2)
                    elif not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Expected one visible leased CUDA card")
                    backend=TorchVoCBackend(ModelConfig(id=str(model),revision=portable_voc.REVISION,device=device,dtype="float16",local_files_only=True),sampling)
                atomic(target,dict(binding=tag,source=h,**repair(backend,v60.short,rows)))
            item=read(target);assert item["binding"]==tag and item["source"]==h
            summary[block["seed"]].update(account(rows,item));hashes[name]=HASH(target)
            atomic(manifest,dict(binding=tag,receipts=hashes,status="running"))
        assert sum(c["n"] for c in summary.values())==(1 if smoke else 256)
        atomic(out/"AUDIT.json",dict(binding=tag,independent=False,cpu_smoke=smoke,by_seed=summary,receipts=hashes,
            scope="Stage-two times cover only actual repairs. Complete generated/total tokens include the first draft once, excluding unused vote, visible96 and Original70 comparison arms. Timings for a full deployed policy require separate measurement."))
        atomic(manifest,dict(binding=tag,receipts=hashes,status="complete"))
    print(dict(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("package","model","phase1","output"):p.add_argument(k,type=Path)
    p.add_argument("--cpu-smoke",action="store_true")
    a=p.parse_args();run(a.package.resolve(),a.model.resolve(),a.phase1.resolve(),a.output.resolve(),a.cpu_smoke)
