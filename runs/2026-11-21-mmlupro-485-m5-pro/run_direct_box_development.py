"""Run the two-arm frozen development study and reconcile fallback and first-pass bills."""
import argparse
from collections import Counter,defaultdict
import fcntl
import json
from pathlib import Path

from direct_box_fallback_live import candidate
from mathbench_choice_readout import load_score_module
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig,ModelConfig
from voc_baseline.data import load_problems
import portable_voc


def run(args):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    source=args.study
    protocol=source/"REGISTRATION.json";seal=read(protocol)
    assert seal["live_worker_sha256"]==portable_voc.hash_file(Path(candidate.__code__.co_filename))
    if args.package:
        from mmlupro_fusion_replication_portable import load_package
        prepared,fusion,_,_=load_package(args.package,args.model)
    else:
        from mmlupro_torch_paired_development import inputs
        prepared=inputs(args.root,args.model)
        fusion=args.root/"mmlu-author-dev-blind-fusion-replication"/"REGISTRATION.json"
    q,plan,sampling,weights,binding=prepared
    assert portable_voc.hash_file(fusion)==seal["fusion_registration"]
    assert q.sha256==seal["original"] and binding["files"]["model.safetensors"]==seal["model"]
    if args.device=="metal":
        backend,_,_=v60.gate.backend_for(REG,plan)
        parent_dir=args.root/"mmlupro-prompt-batch-independent-fresh"
        scorer=load_score_module(parent_dir/read(parent_dir/"REGISTRATION.json")["scorer"])
    else:
        import torch
        from torch_numeric_readout import score_letter_batch
        from torch_voc_backend import TorchVoCBackend
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("Select one leased CUDA GPU")
        backend=TorchVoCBackend(ModelConfig(id=str(args.model),revision=portable_voc.REVISION,device="cuda",
            dtype="float16",local_files_only=True),sampling)
        scorer=score_letter_batch
    rule=BlindFusion(read(fusion));roster=source/"cohort.jsonl"
    assert portable_voc.hash_file(roster)==seal["roster_sha256"]
    if args.old_smoke:
        old=args.root/"mmlu-author-dev-blind-fusion-replication"
        roster=old/"cohort.jsonl"
        assert portable_voc.hash_file(roster)==read(fusion)["roster_sha256"]
    subjects={r["id"]:r for r in map(json.loads,roster.read_text().splitlines())}
    problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
    bank={p.id:p for p in problems}
    assert set(bank)==set(subjects) and len(bank)==len(problems)==96
    groups=[list(subjects)[i:i+8] for i in range(0,len(subjects),8)]
    if args.old_smoke:groups=groups[:1]
    out=args.output;batch_dir=out/"batches";batch_dir.mkdir(parents=True,exist_ok=True)
    meter=defaultdict(lambda:defaultdict(Counter));hashes={}
    executable=dict(registration=portable_voc.hash_file(protocol),runner=portable_voc.hash_file(Path(__file__)),
                    runtime=binding,device=args.device,old_smoke=args.old_smoke)
    with (out/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,ids in enumerate(groups):
            for j,seed in enumerate(seal["seeds"]):
                tag=f"{i:03d}-{seed}.json";file=batch_dir/tag
                order=seal["arms"][::1 if (i+j)%2==0 else -1]
                expected=dict(binding=executable,ids=ids,seed=seed,order=order)
                pairs=[(bank[k],seed) for k in ids]
                if file.exists():receipt=read(file)
                else:
                    runs={}
                    for method in order:
                        if method=="original70":runs[method]=baseline(backend,q,v60,pairs)
                        else:runs[method]=candidate(backend,q,v60,plan,scorer,pairs,[subjects[k] for k in ids],weights,rule)
                    receipt=dict(expected,arms=runs);atomic(file,receipt)
                assert all(receipt[k]==v for k,v in expected.items())
                for method,block in receipt["arms"].items():
                    hits,cost,_,_=check_arm(block,ids,seed,method,bank,parent.regrade)
                    meter[seed][method].update(n=len(hits),correct=sum(hits),**cost)
                cand=receipt["arms"]["direct_box_fallback"];additional=cand["fallback"]
                selected=[row["id"] for row in cand["rows"] if row["original_fallback"]]
                if additional:check_arm(additional,selected,seed,"original70",bank,parent.regrade)
                else:assert not selected
                for field in ("generated","submitted"):
                    assert cand[field]==cand["base"][field]+(additional[field] if selected else 0)
                if args.old_smoke:
                    prior=read(old/"metal"/"batches"/tag)["arms"]["fusion112"]
                    assert all(cand["base"][k]==prior[k] for k in ("generated","submitted","rows"))
                    saved=read(args.root/"mmlu-author-dev-direct-short-fallback"/"batches"/tag)
                    assert selected==saved["ids"]
                    assert all(additional[k]==saved["original"][k] for k in ("generated","submitted"))
                    assert [r["correct"] for r in additional["rows"]]==[r["correct"] for r in saved["original"]["rows"]]
                hashes[tag]=portable_voc.hash_file(file)
                atomic(out/"manifest.json",dict(binding=executable,status="running",receipts=hashes,target=len(groups)*2))
                print(tag,flush=True)
        result={}
        for seed,entries in meter.items():
            orig,cand=(entries[k] for k in seal["arms"])
            result[seed]=dict(delta_pp=100*(cand["correct"]-orig["correct"])/orig["n"],
                generated_saving_pct=100*(1-cand["generated"]/orig["generated"]),
                total_saving_pct=100*(1-(cand["generated"]+cand["submitted"])/(orig["generated"]+orig["submitted"])),
                passes=1000*(cand["correct"]-orig["correct"])>=orig["n"] and cand["generated"]*2<=orig["generated"])
        atomic(out/"AUDIT.json",dict(independent=False,old_smoke=args.old_smoke,by_seed=meter,comparison=result,receipts=hashes))
        atomic(out/"manifest.json",dict(binding=executable,status="complete",receipts=hashes,target=len(groups)*2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("study","model","output"):parser.add_argument(name,type=lambda s:Path(s).resolve())
    for name in ("root","package"):parser.add_argument("--"+name,type=lambda s:Path(s).resolve())
    parser.add_argument("--device",choices=("cuda","metal"),required=True)
    parser.add_argument("--old-smoke",action="store_true")
    run(parser.parse_args())
