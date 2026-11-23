"""Run both VoC policies and the frozen Original70 comparator on one Torch backend."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

from mmlupro_author_cap_development import ARMS, NAME as PRIMARY, audit_arms, collect_shorter
from mmlupro_cap512_confirmation import baseline
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_native_live import collect
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_v60_submitted_audit import read
from torch_numeric_readout import score_letter_batch
from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc


def inputs(root,snapshot):
    from stochastic_voc.adapter import FrozenQAdapter
    from voc_controller.pipeline import settings

    frozen_dir = root/"mmlupro-prompt-batch-independent-fresh"
    seal_file = frozen_dir/"REGISTRATION.json"
    sealed = read(seal_file)
    assert all(portable_voc.hash_file(frozen_dir/name)==digest for name,digest in sealed["artifacts"].items())
    registered = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,registered)
    original = plan["original"]
    assert original==sealed["original"] and original["sha256"]==portable_voc.Q_SHA
    q = FrozenQAdapter(portable_voc.source_path(original["path"]),expected_sha256=original["sha256"])
    fixture = read(root/"cuda-numeric-readout-preflight"/"FIXTURES.json")
    assert fixture["model"]==portable_voc.REPO and fixture["revision"]==portable_voc.REVISION
    assert fixture["weight_sha256"]==portable_voc.MODEL_SHA
    model_files = {name:portable_voc.hash_file(snapshot/name)
                   for name in ("model.safetensors","config.json","generation_config.json","tokenizer.json","tokenizer_config.json")}
    assert model_files["model.safetensors"]==fixture["weight_sha256"]
    assert model_files["tokenizer.json"]==fixture["tokenizer_sha256"]
    for name in ("config.json","generation_config.json","tokenizer_config.json"):
        assert model_files[name]==portable_voc.hash_file(portable_voc.MODEL.with_name(name))
    settings_,_ = settings(REG.with_name("controller.json"))
    binding = dict(model=portable_voc.REPO,revision=portable_voc.REVISION,files=model_files,original_q=q.sha256,
        plan=registered,policy_registration=portable_voc.hash_file(seal_file),
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        torch_backend_sha256=portable_voc.hash_file(Path(TorchVoCBackend.generate_many.__code__.co_filename)),
        torch_scorer_sha256=portable_voc.hash_file(Path(score_letter_batch.__code__.co_filename)))
    return q,plan,settings_.sampling,read(frozen_dir/sealed["candidate"]["weights"]),binding


def roster(root,full):
    source = root/PRIMARY
    audit = read(source/"AUDIT.json")
    file = source/"cohort.jsonl"
    assert portable_voc.hash_file(file)==audit["binding"]["roster_sha256"]
    rows = list(map(json.loads,file.read_text().splitlines()))
    assert len(rows)==96 and len({row["id"] for row in rows})==96
    if full:
        return rows
    physical_cost = Counter()
    for name,digest in audit["batches"].items():
        recorded = checked_receipt(source/"batches"/name,digest)
        for row in recorded["arms"]["original70"]["rows"]:
            physical_cost[row["problem_id"]] += row["output_tokens"]
    # The smallest existing requests are suitable for checking the code path without a large CPU run.
    return sorted(rows,key=lambda row:(physical_cost[row["id"]],row["id"]))[:2]


def run(args, prepared=None, subjects=None):
    import torch
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("This comparison requires a CUDA device.")
    if args.device=="cpu":
        torch.set_num_threads(2)
    q,plan,sampling,weights,binding = prepared if prepared is not None else inputs(args.root,args.model)
    batch = subjects if subjects is not None else roster(args.root,args.full_development)
    file_text = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in batch)
    binding.update(device=args.device,ids=[row["id"] for row in batch],arms=list(ARMS),seeds=list(SEEDS),
                   scope="Exposed author development. Both strategies and Original70 run with the same "
                         "Torch model and sampling configuration. The two-question mode only verifies execution.")
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    path = output/"manifest.json"
    folder = output/"batches"
    folder.mkdir(exist_ok=True)
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous = read(path) if path.is_file() else dict(binding=binding,receipts={},started=utc())
        assert previous["binding"]==binding
        hashes = dict(previous["receipts"])
        if previous.get("status")=="complete":
            assert all(portable_voc.hash_file(folder/name)==digest for name,digest in hashes.items())
            return
        file = output/"cohort.jsonl"
        if file.is_file():
            assert file.read_text()==file_text
        else:
            file.write_text(file_text)
        state = dict(binding=binding,receipts=hashes,started=previous["started"],status="running",
                     states=0,target=len(batch)*len(SEEDS),errors=0,updated=utc())
        atomic(path,state)
        try:
            backend = TorchVoCBackend(ModelConfig(id=str(args.model),revision=portable_voc.REVISION,
                       device=args.device,dtype="float16",local_files_only=True),sampling)
            metadata = dict(backend.metadata,checkpoint_sha256=portable_voc.MODEL_SHA,
                            model_id=portable_voc.REPO,resolved_revision=portable_voc.REVISION)
            original_meta = q.artifact["collection_manifest"]["model"]
            assert all(metadata[key]==original_meta[key] for key in
                       ("model_id","resolved_revision","chat_template_sha256","dtype"))
            bank,_ = load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(file)))
            indexed = {item.id:item for item in bank}
            metrics,changes = (defaultdict(lambda:defaultdict(Counter)) for _ in range(2))
            for group,start in enumerate(range(0,len(batch),BATCH)):
                subjects = batch[start:start+BATCH]
                ids = [row["id"] for row in subjects]
                for i,seed in enumerate(SEEDS):
                    order = list(ARMS)
                    rotation = (group+i)%len(order)
                    order = order[rotation:]+order[:rotation]
                    name = f"{group:03d}-{seed}.json"
                    save = folder/name
                    expected = dict(ids=ids,seed=seed,order=order,registration=binding)
                    if save.exists():
                        saved = checked_receipt(save,hashes[name]) if name in hashes else read(save)
                        assert all(saved[key]==value for key,value in expected.items())
                    else:
                        assert name not in hashes
                        pairs = [(indexed[key],seed) for key in ids]
                        dispatch = dict(original70=lambda:baseline(backend,q,v60,pairs),
                            frozen=lambda:collect(backend,q,v60,plan,score_letter_batch,pairs,subjects,weights,0),
                            native432=lambda:collect_shorter(backend,q,v60,plan,score_letter_batch,pairs,subjects,weights))
                        saved = dict(**expected,arms={arm:dispatch[arm]() for arm in order})
                    audit_arms(saved["arms"],expected,indexed,parent.regrade,metrics[seed],changes[seed])
                    if not save.exists():
                        atomic(save,saved)
                    hashes[name] = portable_voc.hash_file(save)
                    state.update(states=state["states"]+len(ids),updated=utc())
                    atomic(path,state)
                    print(state["states"],state["target"],flush=True)
            atomic(output/"AUDIT.json",dict(binding=binding,device=metadata,receipts=hashes,
                   by_seed=metrics,changes=changes,independent=False))
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(path,state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=lambda name:Path(name).resolve())
    parser.add_argument("model",type=lambda name:Path(name).resolve())
    parser.add_argument("output",type=lambda name:Path(name).resolve())
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--full-development",action="store_true")
    args = parser.parse_args()
    run(args)
