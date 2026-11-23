"""Run resumable matched CUDA batches of the first three action-training alternatives."""
import argparse
from collections import Counter,defaultdict
import fcntl
from pathlib import Path
from time import perf_counter

from arc_option_visibility import collect as visible
from arc_short_vote_development import vote
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fusion_replication_portable import load_package
from mmlupro_v60_submitted_audit import read
from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import DataConfig,ModelConfig
from voc_baseline.data import load_problems
import portable_voc

ARMS=["original70","short_vote","visible96"]


def run(model,output,cpu_smoke):
    import torch
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    package=Path(__file__).resolve().parent
    prepared,_,_,_=load_package(package/"base",model)
    q,_,sampling,_,binding=prepared
    stage=read(package/"study"/"AUDIT.json");roster=package/"study"/"cohort.jsonl"
    assert portable_voc.hash_file(roster)==stage["roster_sha256"] and stage["development_only"] and stage["n"]==128
    device="cpu" if cpu_smoke else "cuda"
    if not cpu_smoke and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise RuntimeError("The job must see one leased CUDA card.")
    if cpu_smoke:torch.set_num_threads(2)
    backend=TorchVoCBackend(ModelConfig(id=str(model),revision=portable_voc.REVISION,device=device,dtype="float16",local_files_only=True),sampling)
    if cpu_smoke:roster=package/"study"/"old-smoke.jsonl"
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
    bank={p.id:p for p in data}
    assert len(bank)==len(data)==(1 if cpu_smoke else 128)
    batches=output/"batches";batches.mkdir(parents=True,exist_ok=True)
    result=defaultdict(lambda:defaultdict(Counter));hashes={}
    seeds=stage["seeds"][:1] if cpu_smoke else stage["seeds"]
    target=((len(data)+7)//8)*len(seeds)
    run_id=dict(sha256sums=portable_voc.hash_file(package/"SHA256SUMS"),roster=portable_voc.hash_file(roster),runtime=binding,
                device=device,cpu_smoke=cpu_smoke,q=q.sha256)
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for offset in range(0,len(data),8):
            batch=data[offset:offset+8];ids=[p.id for p in batch]
            for j,seed in enumerate(seeds):
                k=(offset//8+j)%len(ARMS);order=ARMS[k:]+ARMS[:k]
                pairs=[(p,seed) for p in batch]
                name=f"{offset//8:03d}-{seed}.json";file=batches/name
                if not file.exists():
                    arms={}
                    for tag in order:
                        if tag=="original70":arms[tag]=baseline(backend,q,v60,pairs)
                        elif tag=="short_vote":arms[tag]=vote(backend,q,v60,pairs)
                        else:
                            start=perf_counter();rows=visible(backend,v60.short,batch,seed)
                            for r in rows:r.update(answer=r"\boxed{"+r["value"]+"}",seed=seed,action="visible96")
                            arms[tag]=dict(rows=rows,generated=sum(r["generated"] for r in rows),submitted=sum(r["submitted"] for r in rows),
                                           seconds=perf_counter()-start)
                    atomic(file,dict(binding=run_id,ids=ids,seed=seed,order=order,arms=arms))
                b=read(file);assert (b["binding"],b["ids"],b["seed"],b["order"])==(run_id,ids,seed,order)
                for tag in order:
                    arm=b["arms"][tag];hits,cost,_,_=check_arm(arm,ids,seed,tag,bank,parent.regrade)
                    result[seed][tag].update(n=len(batch),correct=sum(hits),**cost)
                    if tag=="short_vote":
                        fb=arm["fallback"];tie=[r["id"] for r in arm["rows"] if r["action"]=="original_tiebreak"]
                        assert bool(tie)==bool(fb)
                        if fb:check_arm(fb,tie,seed,"original70",bank,parent.regrade)
                        for a,k_ in (("generated","gen"),("submitted","sub")):
                            assert arm[a]==sum(d[k_] for r in arm["rows"] for d in r["draws"])+(fb[a] if fb else 0)
                hashes[name]=portable_voc.hash_file(file)
                atomic(output/"manifest.json",dict(status="running",target=target,receipts=hashes,binding=run_id))
                print(name,flush=True)
        assert len(hashes)==target
        atomic(output/"AUDIT.json",dict(independent=False,cpu_smoke=cpu_smoke,arms=ARMS,by_seed=result,receipts=hashes,binding=run_id))
        atomic(output/"manifest.json",dict(status="complete",target=target,receipts=hashes,binding=run_id))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path);parser.add_argument("output",type=Path);parser.add_argument("--cpu-smoke",action="store_true")
    args=parser.parse_args();run(args.model.resolve(),args.output.resolve(),args.cpu_smoke)
