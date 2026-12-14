"""Run the registered blind-fusion development replication on one backend."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path

from freeze_mmlupro_blind_fusion_replication import NAME
from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import collect_shorter
from mmlupro_blind_fusion_decision import BlindFusion
from mmlupro_blind_fusion_live import collect
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_route_confirmation import BATCH, REG, SEEDS
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig, ModelConfig
from voc_baseline.data import load_problems
import portable_voc


ARMS = ("original70", "native432", "fusion112")


def run(args, prepared=None, registration=None, roster_file=None, output=None):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    if prepared is None:
        source = args.root / NAME
        registration = source / "REGISTRATION.json"
        roster_file = source / "cohort.jsonl"
        output = source / args.device
        prepared = inputs(args.root,args.model)
    if registration is None or roster_file is None or output is None:
        raise ValueError("Specify the frozen registration, cohort, and receipt directory.")
    register, cohort = registration, roster_file
    seal = read(register)
    q, plan, sampling, weights, binding = prepared
    assert binding["plan"] == seal["registered_plan_sha256"]
    assert portable_voc.hash_file(cohort) == seal["roster_sha256"]
    assert seal["plan"]["seed"] == list(SEEDS) and all(len(group)==BATCH for group in seal["plan"]["groups"])
    roster = list(map(json.loads, cohort.read_text().splitlines()))
    assert [row["id"] for row in roster] == sum(seal["plan"]["groups"], [])
    subjects = {row["id"]:row for row in roster}
    loaded, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(cohort)))
    problems = {row.id:row for row in loaded}
    assert q.sha256 == seal["original"] and binding["files"]["model.safetensors"] == seal["model"]
    rule = BlindFusion(seal)
    if args.device == "metal":
        backend, _, _ = v60.gate.backend_for(REG,plan)
        base = args.root / "mmlupro-prompt-batch-independent-fresh"
        scorer = load_score_module(base / read(base/"REGISTRATION.json")["scorer"])
    else:
        import torch
        from torch_numeric_readout import score_letter_batch
        from torch_voc_backend import TorchVoCBackend

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The replication requires a confirmed CUDA device.")
        if args.device == "cpu":
            torch.set_num_threads(2)
        backend = TorchVoCBackend(ModelConfig(id=str(args.model), revision=portable_voc.REVISION,
                               device=args.device, dtype="float16", local_files_only=True), sampling)
        scorer = score_letter_batch
    charters = (Path(__file__), Path(BlindFusion.first.__code__.co_filename), Path(collect.__code__.co_filename))
    binding = dict(binding, device=args.device, source_registration=portable_voc.hash_file(register),
                   executable={path.name:portable_voc.hash_file(path) for path in charters})
    directory = output
    batches = directory / "batches"
    batches.mkdir(parents=True,exist_ok=True)
    status = directory / "manifest.json"
    with (directory/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initial = dict(binding=binding, started=utc(), receipts={})
        prior = read(status) if status.is_file() else initial
        assert prior["binding"] == binding
        known = prior["receipts"]
        cases = seal["plan"]["groups"]
        for name,digest in known.items():
            checked_receipt(batches/name,digest)
        if prior.get("status") == "complete":
            assert len(known) == len(cases)*len(SEEDS)
            return
        state = dict(prior, status="running", updated=utc(), target=len(problems)*len(SEEDS), errors=0, states=0)
        ledger = defaultdict(lambda:defaultdict(Counter))
        improvements = defaultdict(Counter)
        setup_limit = len(cases) if args.groups is None else min(args.groups,len(cases))
        atomic(status,state)
        try:
            for group,ids in enumerate(cases[:setup_limit]):
                for i,seed in enumerate(SEEDS):
                    order = list(ARMS)
                    rotate = (group+i)%len(order)
                    order = order[rotate:]+order[:rotate]
                    name = f"{group:03d}-{seed}.json"
                    path = batches/name
                    expected = dict(ids=ids, seed=seed, order=order, binding=binding)
                    new = not path.exists()
                    if new:
                        pairs = [(problems[key],seed) for key in ids]
                        subjects_ = [subjects[key] for key in ids]
                        actions = dict(original70=lambda:baseline(backend,q,v60,pairs),
                            native432=lambda:collect_shorter(backend,q,v60,plan,scorer,pairs,subjects_,weights),
                            fusion112=lambda:collect(backend,q,v60,plan,scorer,pairs,subjects_,weights,rule))
                        receipt = dict(**expected, arms={arm:actions[arm]() for arm in order})
                    else:
                        receipt = checked_receipt(path,known[name]) if name in known else read(path)
                        assert all(receipt[key]==value for key,value in expected.items())
                    data = receipt["arms"]
                    assert set(data) == set(order)
                    assert [row["entry_action"] for row in data["native432"]["rows"]] == [
                            row["entry_action"] for row in data["fusion112"]["rows"]]
                    output = {}
                    for arm,rows in data.items():
                        hits,cost,_,_ = check_arm(rows,ids,seed,arm,problems,parent.regrade)
                        ledger[seed][arm].update(n=len(hits),correct=sum(hits),**cost)
                        output[arm] = hits
                    for old,new_hit in zip(output["original70"],output["fusion112"],strict=True):
                        improvements[seed].update(corrected=int(new_hit>old),regressed=int(new_hit<old))
                    if new:
                        atomic(path,receipt)
                    known[name] = portable_voc.hash_file(path)
                    state.update(states=state["states"]+len(ids), updated=utc())
                    atomic(status,state)
                    print(state["states"], state["target"], flush=True)
            full = state["states"] == state["target"]
            state["status"] = "complete" if full else "partial"
            audit = dict(binding=binding,by_seed=ledger,changes=improvements,receipts=known,
                         states=state["states"], independent=False, errors=0)
            if full:
                summary = {}
                for seed, arms in ledger.items():
                    old, new_arm = arms["original70"], arms["fusion112"]
                    delta = 100*(new_arm["correct"]-old["correct"])/old["n"]
                    saving = 100*(1-new_arm["generated"]/old["generated"])
                    total = 100*(1-(new_arm["generated"]+new_arm["submitted"])/(old["generated"]+old["submitted"]))
                    summary[seed] = dict(delta_pp=delta, generated_saving_pct=saving, total_saving_pct=total,
                                         seconds=[old["seconds"],new_arm["seconds"]], passes=delta>=.1 and saving>=50.)
                audit["summary"] = summary
            atomic(directory/("AUDIT.json" if full else "PARTIAL.json"),audit)
        except BaseException as error:
            state.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(status,state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=lambda value:Path(value).resolve())
    parser.add_argument("model",type=lambda value:Path(value).resolve())
    parser.add_argument("--device",choices=("metal","cuda"),default="cuda")
    parser.add_argument("--groups",type=int,help="Optionally run only the first N registered groups.")
    args = parser.parse_args()
    if args.groups is not None and args.groups<1:
        parser.error("--groups must be positive")
    run(args)
