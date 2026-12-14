"""Plan or collect only second-segment actions on a verified phase-one training run."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path

from continue_capped_short_draft import collect,values,CAP
from mmlupro_blind_option_vectors import atomic
from mmlupro_fusion_replication_portable import load_package
from mmlupro_v60_submitted_audit import read
from run_action_training_phase2 import checked_source,first_drafts
from portable_voc import hash_file,REVISION
from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import ModelConfig


def plan(package,phase1,smoke):
    audit,bank=checked_source(package,phase1,smoke)
    inputs={}; eligible=Counter()
    for name,h in sorted(audit["receipts"].items()):
        src=phase1/"batches"/name
        assert hash_file(src)==h
        batch=read(src)
        rows=first_drafts(batch,bank)
        for _,d,c in rows:
            if d["finish"]=="length":
                assert len(d["draft_ids"])==CAP and d["readout"] is not None
                eligible[str(c["seed"])]+=1
        inputs[name]=rows
    return audit,inputs,dict(eligible)


def run(package,phase1,model=None,out=None,smoke=False):
    audit,batches,eligible=plan(package,phase1,smoke)
    summary=dict(eligible_by_seed=eligible,new_calls=sum(eligible.values()),maximum_sampled_tail_tokens=sum(eligible.values())*CAP,
                 parent=hash_file(phase1/"AUDIT.json"),cpu_smoke=smoke)
    if out is None:
        print(summary);return summary
    assert out!=phase1 and not out.is_relative_to(phase1) and not phase1.is_relative_to(out)
    assert model is not None and out!=model and not out.is_relative_to(model)
    tag=dict(plan=summary,model=audit["binding"]["runtime"],runner=hash_file(Path(__file__)),
             action=hash_file(Path(collect.__code__.co_filename)),device="cpu" if smoke else "cuda")
    folder=out/"batches";folder.mkdir(parents=True,exist_ok=True)
    backend=None
    receipts={};stats=Counter()
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=out/"manifest.json"
        if manifest.exists():
            prior=read(manifest);assert prior["binding"]==tag
            for name,h in prior["receipts"].items():assert name in batches and hash_file(folder/name)==h
        for name,rows in batches.items():
            path=folder/name;h=audit["receipts"][name]
            if not path.exists():
                if any(d["finish"]=="length" for _,d,_ in rows):
                    if backend is None:
                        import torch
                        from stochastic_voc import evidence_restart as v60
                        prepared,*_=load_package(package/"base",model)
                        q,_,sampling,_,bound=prepared
                        assert q.sha256==audit["binding"]["q"] and bound==tag["model"]
                        if smoke:torch.set_num_threads(2)
                        elif not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Expected one leased CUDA device")
                        backend=TorchVoCBackend(ModelConfig(id=str(model),revision=REVISION,device=tag["device"],
                                                           dtype="float16",local_files_only=True),sampling)
                    result=collect(backend,v60.short,rows)
                else:result=dict(rows=[],seconds=0.)
                atomic(path,dict(binding=tag,source=h,**result))
            raw=read(path);assert raw["binding"]==tag and raw["source"]==h
            extended={a["id"]:a for a in raw["rows"]};assert len(extended)==len(raw["rows"])
            for question,d,c in rows:
                a=extended.pop(question["id"],None)
                before,after,ctrl=values(question,d,c,a)
                stats.update(states=1,eligible=int(a is not None),first_correct=int(before[0]),extend_correct=int(after[0]),
                             fixed_policy_gen=int(after[1]),fixed_policy_total=int(after[2]),original_correct=int(ctrl[0]))
                if a:
                    ro=a["readout"] or {}
                    stats.update(collection_generated=len(a["tail_ids"])+ro.get("generated",0),
                                 collection_submitted=a["prefix_len"]+ro.get("submitted",0))
            assert not extended
            stats.update(component_seconds=raw["seconds"])
            receipts[name]=hash_file(path)
            atomic(manifest,dict(binding=tag,receipts=receipts,status="running"))
        assert stats["eligible"]==summary["new_calls"] and stats["states"]==(1 if smoke else 256)
        atomic(out/"AUDIT.json",dict(binding=tag,receipts=receipts,stats=stats))
        atomic(manifest,dict(binding=tag,receipts=receipts,status="complete"))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("package",type=Path);p.add_argument("phase1",type=Path)
    p.add_argument("--model",type=Path);p.add_argument("--output",type=Path);p.add_argument("--cpu-smoke",action="store_true")
    a=p.parse_args()
    if bool(a.model)!=bool(a.output):p.error("Supply both --model and --output for collection, or neither for the count.")
    run(a.package.resolve(),a.phase1.resolve(),a.model.resolve() if a.model else None,a.output.resolve() if a.output else None,a.cpu_smoke)
