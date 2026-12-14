"""Acquire paired blinded holdout receipts with a frozen Torch execution package."""

import argparse
import fcntl
import json
from pathlib import Path
import sys

from mmlupro_fusion_holdout_protocol import blinded
from mmlupro_fusion_replication_portable import load_package
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_fusion_live import collect
from mmlupro_cap512_confirmation import baseline
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_v60_submitted_audit import read
from torch_numeric_readout import score_letter_batch
from torch_voc_backend import TorchVoCBackend
from voc_baseline.config import ModelConfig
import portable_voc


def run_arms(backend, q, v60, plan, scorer, rows, weights, rule, seed, order):
    pairs = [(blinded(row), seed) for row in rows]
    functions = {
        "original70": lambda:baseline(backend,q,v60,pairs),
        "candidate": lambda:collect(backend,q,v60,plan,scorer,pairs,rows,weights,rule),
    }
    result = {arm:functions[arm]() for arm in order}
    for arm, body in result.items():
        for record in body["rows"]:
            # The remote correctness values are placeholder telemetry and have no scoring role.
            record.pop("correct",None)
            if arm == "original70":
                record["raw"].pop("correct",None)
    return result


def run(args):
    import torch
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    portable_voc.bridge()
    if not args.check_only and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise RuntimeError("Expose exactly one CUDA device for the shared-instance acquisition.")
    protocol_path = args.protocol / "PROTOCOL.json"
    protocol = read(protocol_path)
    package, rule_file, _, _ = load_package(args.package,args.model)
    q, plan, sampling, weights, package_seal = package
    rule = BlindFusion(read(rule_file))
    assert q.sha256 == protocol["q"]
    assert package_seal["files"]["model.safetensors"] == protocol["model"]
    frozen = args.protocol / "RELEASE.json"
    if frozen.is_file():
        release = read(frozen)
        assert release["protocol_sha256"] == portable_voc.hash_file(protocol_path)
        assert release["candidate_registration_sha256"] == portable_voc.hash_file(rule_file)
        assert release["package_manifest_sha256"] == package_seal["package_sha256"]
        assert release["worker_sha256"] == portable_voc.hash_file(Path(__file__))
        from mmlupro_fusion_holdout_protocol import blinded as projection
        assert release["protocol_code_sha256"] == portable_voc.hash_file(Path(projection.__code__.co_filename))
    elif not args.check_only:
        raise FileNotFoundError("The candidate release receipt is required for holdout inference.")
    panels = {}
    for name, panel in protocol["panels"].items():
        panel_path = (args.protocol / panel["file"]).resolve()
        assert panel_path.parent == args.protocol
        assert portable_voc.hash_file(panel_path) == panel["prompts_sha256"]
        rows = list(map(json.loads,panel_path.read_text().splitlines()))
        assert len(rows) == panel["questions"] == len({blinded(row).id for row in rows})
        panels[name] = rows
    if args.check_only:
        print(json.dumps(dict(panels={name:len(rows) for name,rows in panels.items()},states=protocol["total_states"])))
        return
    backend = TorchVoCBackend(ModelConfig(id=str(args.model), revision=package_seal["revision"], device="cuda",
                           dtype="float16", local_files_only=True),sampling)
    metadata = q.artifact["collection_manifest"]["model"]
    assert backend.metadata["chat_template_sha256"] == metadata["chat_template_sha256"]
    args.output.mkdir(parents=True,exist_ok=True)
    manifest = args.output / "manifest.json"
    binding = dict(registration=portable_voc.hash_file(frozen), model=protocol["model"], q=protocol["q"],
                   device="cuda", worker=release["worker_sha256"])
    with (args.output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.is_file() else dict(binding=binding, receipts={}, started=utc())
        assert prior["binding"] == binding
        receipts = prior["receipts"]
        state = dict(prior, states=0, target=protocol["total_states"],errors=0,status="running")
        atomic(manifest,state)
        try:
            for name, panel in protocol["panels"].items():
                folder = args.output/"batches"/name
                folder.mkdir(parents=True,exist_ok=True)
                panel_receipts = receipts.setdefault(name,{})
                for group in panel["schedule"]:
                    rows = [panels[name][i] for i in group["offsets"]]
                    ids = [row["id"] for row in rows]
                    for seed in protocol["seeds"]:
                        order = group["order_by_seed"][str(seed)]
                        batch_file = f'{group["batch"]:03d}-{seed}.json'
                        path = folder/batch_file
                        expected = dict(registration=binding["registration"], ids=ids, seed=seed, order=order)
                        if path.exists():
                            data = checked_receipt(path,panel_receipts[batch_file]) if batch_file in panel_receipts else read(path)
                            assert all(data[key] == value for key,value in expected.items())
                        else:
                            assert batch_file not in panel_receipts
                            arms = run_arms(backend,q,v60,plan,score_letter_batch,rows,weights,rule,seed,order)
                            atomic(path,dict(**expected,arms=arms))
                        panel_receipts[batch_file] = portable_voc.hash_file(path)
                        state.update(states=state["states"]+len(rows),updated=utc())
                        atomic(manifest,state)
                        print(state["states"],state["target"],flush=True)
                assert len(panel_receipts) == panel["paired_batches"]
            assert state["states"] == state["target"] and set(receipts) == set(panels)
            state["status"] = "complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(manifest,state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package","protocol","model","output"):
        parser.add_argument(key,type=lambda value:Path(value).resolve())
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    sys.path.insert(0,str(args.package))
    run(args)
