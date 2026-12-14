"""Measure a larger native budget only on the affected development branch."""

from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_author_cap_development import NAME as PARENT
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_native_live import near
from mmlupro_route_confirmation import BATCH, REG
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlu-author-dev-native608-development"
CAP = 608


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    root = root.resolve()
    source = root / PARENT
    audit_file = source / "AUDIT.json"
    audit = read(audit_file)
    previous = read(source / "manifest.json")
    assert (previous["status"], previous["states"], previous["errors"]) == ("complete", 192, 0)
    assert previous["binding"] == audit["binding"] and previous["receipts"] == audit["batches"]
    cohort = source / "cohort.jsonl"
    assert portable_voc.hash_file(cohort) == audit["binding"]["roster_sha256"]
    problems, _ = load_problems(DataConfig(source="jsonl", split="train", partition="all", limit=None, path=str(cohort)))
    bank = {p.id:p for p in problems}
    official = root / "mmlupro-prompt-batch-independent-fresh"
    official_registration = official / "REGISTRATION.json"
    frozen = read(official_registration)
    assert portable_voc.hash_file(official_registration) == audit["binding"]["previous_registration"]
    assert all(portable_voc.hash_file(official / name) == digest for name, digest in frozen["artifacts"].items())
    config = portable_voc.verify_inputs(REG, portable_voc.hash_file(REG))
    assert config["original"] == frozen["original"]
    jobs = []
    for name, digest in sorted(audit["batches"].items()):
        receipt = checked_receipt(source / "batches" / name, digest)
        assert receipt["registration"] == audit["binding"]
        short = receipt["arms"]["native432"]
        rows = [row for row in short["rows"] if row["executed_path"] == "native_replacement_432"]
        if rows:
            jobs.append((name,digest,receipt["seed"],rows,short["policy_paths"]["native_replacement_432"]))
    binding = dict(cap=CAP, development_receipts=portable_voc.hash_file(audit_file),
                   development_roster=audit["binding"]["roster_sha256"],
                   fallback_registration=audit["binding"]["previous_registration"],
                   runner_sha256=portable_voc.hash_file(Path(__file__)),
                   scope="Development only. Physically measure the 608-token path on the exact native subset "
                         "from the same previously measured 96-question batches. The unchanged branch comes "
                         "from the prior measured ledger. Combining the results is replay, not live policy timing.")
    folder = root / NAME
    receipts = folder / "batches"
    receipts.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(binding=binding, receipts={}, started=utc())
        assert prior["binding"] == binding
        hashes = dict(prior["receipts"])
        if prior.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts / n) == digest for n,digest in hashes.items())
            return
        board = dict(binding=binding, receipts=hashes, status="running", states=0, errors=0,
                     target=sum(len(rows) for _,_,_,rows,_ in jobs), started=prior["started"], updated=utc())
        atomic(manifest, board)
        try:
            backend,q,_ = v60.gate.backend_for(REG, config)
            assert q.sha256 == portable_voc.Q_SHA
            scorer = load_score_module(official / frozen["scorer"])
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            totals = defaultdict(lambda: defaultdict(Counter))
            for name,digest,seed,base,paid in jobs:
                ids = [row["id"] for row in base]
                expected = dict(ids=ids, seed=seed, source=digest)
                path = receipts / name
                if path.exists():
                    receipt = checked_receipt(path,hashes[name]) if name in hashes else read(path)
                    assert all(receipt[k] == value for k,value in expected.items())
                else:
                    assert name not in hashes
                    pairs = [(bank[key],seed) for key in ids]
                    receipt = dict(**expected, arm=near(backend,q,v60,config,scorer,pairs,CAP))
                result = receipt["arm"]
                hits,cost,_,_ = check_arm(result,ids,seed,"native608",bank,parent.regrade)
                totals[seed]["native608"].update(n=len(hits), correct=sum(hits), **cost)
                totals[seed]["native432"].update(n=len(base), correct=sum(r["correct"] for r in base), **paid)
                for old,new in zip(base,result["rows"],strict=True):
                    initial = "truncated" if old["raw_readout"] is not None else "natural"
                    totals[seed][initial].update(n=1, improved=int(new["correct"] > old["correct"]),
                                                  regressed=int(new["correct"] < old["correct"]))
                if not path.exists():
                    atomic(path,receipt)
                hashes[name] = portable_voc.hash_file(path)
                board.update(states=board["states"]+len(base),updated=utc())
                atomic(manifest,board)
                print(board["states"],board["target"],flush=True)
            assert board["states"] == board["target"] and len(hashes) == len(jobs)
            replay = {}
            for seed,parts in totals.items():
                new,old = (parts[arm] for arm in ("native608","native432"))
                record = audit["by_seed"][str(seed)]
                combo = {key:record["native432"][key] + new[key] - old[key]
                         for key in ("correct","generated","submitted")}
                original = record["original70"]
                delta = combo["correct"] - original["correct"]
                replay[seed] = dict(**combo, correct_delta=delta,
                    generated_saving_pct=100*(1-combo["generated"]/original["generated"]),
                    total_saving_pct=100*(1-(combo["generated"]+combo["submitted"])/(original["generated"]+original["submitted"])),
                    passes=delta*1000 >= original["n"] and 2*combo["generated"]<=original["generated"])
            atomic(folder / "AUDIT.json",dict(binding=binding,batches=hashes,by_seed=totals,replay=replay,independent=False))
            board["status"] = "complete"
        except BaseException as error:
            board.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            board["updated"] = utc()
            atomic(manifest,board)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
