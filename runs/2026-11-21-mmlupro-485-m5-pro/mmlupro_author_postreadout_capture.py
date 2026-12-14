"""Reproduce the paid 432-token development readouts and retain deployment-visible signals."""

import fcntl
from pathlib import Path
import sys

import numpy as np

from mmlupro_author_cap_development import NAME as PRIMARY
from mmlupro_cap512_raw_readout import CUE
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_incremental_readout_development import log_scores
from mmlupro_route_confirmation import BATCH, REG, options
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


NAME = "mmlu-author-dev-postreadout-capture"


def capture(backend,v60,plan,pairs,rows):
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    meter = RequestLedger(backend)
    states = v60.checkpoint(meter,pairs,64)
    drafts = v60.decode(meter,pairs,states,0.,432,plan["phase"])
    cue = meter.encode(CUE)
    evidence = []
    for (problem,seed),row,prior,draft in zip(pairs,rows,states,drafts,strict=True):
        assert (problem.id,seed) == (row["id"],row["seed"])
        original = row["raw_readout"]
        assert (original is not None) == (draft is not None and draft["finish_reason"]=="length")
        if original is None:
            continue
        choices = options(problem.question)
        choice_ids = [meter.encode(value+"}") for value in choices]
        prefix = v60.short.complete_state_input(meter,prior)
        prompt = prefix+draft["token_ids"]+cue
        scores = log_scores(backend,prompt,choice_ids)
        ordered = np.argsort(-scores,kind="stable")
        winner,second = ordered[:2]
        assert choices[winner] == original["value"]
        assert np.isclose(scores[winner]-scores[second],original["margin"],atol=1e-5)
        assert len(choice_ids[winner]) == original["generated"]
        assert len(prompt)+len(choice_ids)*(max(map(len,choice_ids))-1) == original["submitted"]
        evidence.append(dict(id=problem.id,seed=seed,options=choices,scores=scores.tolist(),
            raw_value=original["value"],margin=float(scores[winner]-scores[second]),
            draft_text=draft["text"],draft_generated=len(draft["token_ids"]),prefix_generated=len(prior.reasoning)))
    return evidence,dict(generated=meter.generated,submitted=meter.submitted,decode_requests=meter.calls)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    root = root.resolve()
    parent = root / PRIMARY
    audit_file = parent / "AUDIT.json"
    proof = read(audit_file)
    state = read(parent / "manifest.json")
    assert (state["status"],state["states"],state["errors"]) == ("complete",192,0)
    assert state["binding"] == proof["binding"] and state["receipts"] == proof["batches"]
    roster = parent / "cohort.jsonl"
    assert portable_voc.hash_file(roster) == proof["binding"]["roster_sha256"]
    bank,_ = load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
    problems = {p.id:p for p in bank}
    plan = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    jobs = {}
    for name,digest in sorted(proof["batches"].items()):
        old = checked_receipt(parent/"batches"/name,digest)
        rows = [row for row in old["arms"]["native432"]["rows"] if row["executed_path"]=="native_replacement_432"]
        count = sum(row["raw_readout"] is not None for row in rows)
        if count:
            jobs[name] = (digest,old["seed"],rows,count)
    binding = dict(development_sha256=portable_voc.hash_file(audit_file),
        runner_sha256=portable_voc.hash_file(Path(__file__)),
        readout_sha256=portable_voc.hash_file(Path(log_scores.__code__.co_filename)),
        registration=portable_voc.hash_file(REG),model=portable_voc.MODEL_SHA,
        scope="Exposed MMLU development only. Reconstruct original physical native batches and "
              "capture the same paid readout logits and text. The capture does not choose fallback actions.")
    folder = root / NAME
    receipts = folder / "batches"
    receipts.mkdir(parents=True,exist_ok=True)
    path = folder / "manifest.json"
    with (folder/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(path) if path.exists() else dict(binding=binding,receipts={},started=utc())
        assert prior["binding"] == binding
        hashes = dict(prior["receipts"])
        if prior.get("status") == "complete":
            assert all(portable_voc.hash_file(receipts/name)==digest for name,digest in hashes.items())
            return
        manifest = dict(binding=binding,started=prior["started"],receipts=hashes,status="running",
            states=0,target=sum(job[-1] for job in jobs.values()),errors=0,updated=utc())
        atomic(path,manifest)
        try:
            backend,q,_ = v60.gate.backend_for(REG,plan)
            assert q.sha256 == portable_voc.Q_SHA
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            all_rows = []
            for name,(digest,seed,rows,count) in jobs.items():
                file = receipts/name
                expected = dict(source=digest,seed=seed,ids=[row["id"] for row in rows])
                if file.exists():
                    record = checked_receipt(file,hashes[name]) if name in hashes else read(file)
                    assert all(record[key]==value for key,value in expected.items())
                else:
                    assert name not in hashes
                    pairs = [(problems[row["id"]],seed) for row in rows]
                    evidence,charges = capture(backend,v60,plan,pairs,rows)
                    record = dict(**expected,rows=evidence,reconstruction_cost=charges)
                    atomic(file,record)
                assert [row["id"] for row in record["rows"]] == [row["id"] for row in rows if row["raw_readout"] is not None]
                assert len(record["rows"]) == count
                hashes[name] = portable_voc.hash_file(file)
                all_rows.extend(record["rows"])
                manifest.update(states=len(all_rows),updated=utc())
                atomic(path,manifest)
                print(manifest["states"],manifest["target"],flush=True)
            assert len({(row["id"],row["seed"]) for row in all_rows}) == manifest["target"] == len(all_rows)
            atomic(folder/"AUDIT.json",dict(binding=binding,receipts=hashes,observations=len(all_rows),independent=False))
            manifest["status"] = "complete"
        except BaseException as error:
            manifest.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            manifest["updated"] = utc()
            atomic(path,manifest)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
