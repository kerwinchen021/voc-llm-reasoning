"""Complete the measured extra-320 action on the exposed 485-question panel."""

from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import sys

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_continuation import account, measure
from mmlupro_cap512_mid_resume import LIMIT
from mmlupro_cap512_mid_resume_routing import audit_attempt
from mmlupro_cap512_transfer_panel import NAME as TRANSFER
from mmlupro_initial_cap_checkpoint import checked_batch, controls, reconcile
from mmlupro_route_confirmation import BATCH,REG
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-mid-transfer-485-development"
ARCHIVE = "mmlupro-cap512-mid-transfer-485-grouped-probe-development"
DIAGNOSTIC = "MATCHED_BATCH_043-102529.json"
EXPECTED = {102529:(208,195),102533:(198,172)}


def ended_before_cap(receipt):
    return receipt is not None and receipt["generated"]<LIMIT and receipt["finish"]!="length"


def required_slots(block):
    long = block["continuations"]["512"]
    return [i for i,r in enumerate(long) if r is not None] if any(
        r is not None and not ended_before_cap(r) for r in long) else []


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,questions,seeds,batches = controls(root,"485")
    acquisition = root/TRANSFER/"ACQUISITION.json"
    reference = read(acquisition)
    assert reference["registration"]["model"]==portable_voc.MODEL_SHA
    assert reference["registration"]["q"]==portable_voc.Q_SHA and tuple(seeds)==tuple(EXPECTED)
    stamp = portable_voc.hash_file(portable_voc.CROSS)
    assert reference["registration"]["cross_registration"]==stamp
    plan = portable_voc.verify_inputs(portable_voc.CROSS,stamp)
    development = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    scorer_path = portable_voc.source_path(development["scorer_path"])
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    archive = root/ARCHIVE
    diagnostic = archive/"diagnostics"/DIAGNOSTIC
    archived_manifest = archive/"manifest.json"
    interrupted = read(archived_manifest)
    original_source = Path(__file__).with_name("archived-run-sources")/(Path(__file__).stem+"-subset-batches.py")
    assert interrupted["registration"]["runner"]==portable_voc.hash_file(original_source)
    assert interrupted["registration"]["sources"]==sources and interrupted["status"]=="interrupted"
    archived = {p.name:portable_voc.hash_file(p) for p in (archive/"batches").glob("*.json")}
    repair = dict(manifest=portable_voc.hash_file(archived_manifest),saved_batches=archived,
                  matched_diagnostic=portable_voc.hash_file(diagnostic))
    protocol = dict(registration=stamp,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        sources=sources,tokenizer=portable_voc.hash_file(tokenizer_path),scorer=portable_voc.hash_file(scorer_path),
        runner=portable_voc.hash_file(Path(__file__)),measurement=portable_voc.hash_file(Path(measure.__code__.co_filename)),
        limit=LIMIT,recovery=repair)
    output = root/NAME
    (output/"batches").mkdir(parents=True,exist_ok=True)
    status = output/"manifest.json"
    with (output/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(status) if status.exists() else dict(registration=protocol,started=utc())
        assert prior["registration"]==protocol
        if prior.get("status")=="complete":
            audit = read(output/"AUDIT.json")
            assert audit["registration"]==protocol
            assert all(portable_voc.hash_file(output/"batches"/name)==digest for name,digest in audit["batches"].items())
            return
        manifest = dict(registration=protocol,started=prior["started"],status="running",states=0,capped=0,
                        physical=0,reused=0,retained_physical=0,new_physical=0,target=970,errors=0)
        atomic(status,manifest)
        try:
            backend,q,bank = v60.gate.backend_for(portable_voc.CROSS,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(questions)
            scorer = load_score_module(scorer_path)
            warm = backend.prepare("What is two plus three?")
            backend.generate_many([(warm,24,103329+i,True) for i in range(BATCH)])
            totals,seconds = defaultdict(lambda:defaultdict(Counter)),defaultdict(Counter)
            hashes,visited = {},set()
            for name,ids,seed,_,base,_ in batches:
                digest = reference["batches"][name]
                block = checked_batch(acquisition.parent/"batches"/name,digest)
                assert (block["ids"],block["seed"],block["base"])==(ids,seed,base)
                filename = output/"batches"/name
                physical = required_slots(block)
                if not filename.exists():
                    old = checked_batch(archive/"batches"/name,archived[name]) if name in archived else None
                    if old is not None:
                        assert (old["ids"],old["seed"],old["anchor"])==(ids,seed,digest)
                    if not physical:
                        results,timing,origin = block["continuations"]["512"],{"decode":0.,"readout":0.},"previous_natural_end"
                    elif old is not None and physical==old["physical"]:
                        results,timing,origin = old["rows"],old["seconds"],"retained_same_group"
                    elif name==DIAGNOSTIC.removeprefix("MATCHED_BATCH_"):
                        match = checked_batch(diagnostic,repair["matched_diagnostic"])
                        assert (match["ids"],match["seed"],match["anchor"])==(ids,seed,digest)
                        assert match["regrouped_receipt_sha256"]==archived[name]
                        results,timing,origin = match["rows"],match["seconds"],"repaired_same_group"
                    else:
                        pairs = [(bank[qid],seed) for qid in ids]
                        results,timing = measure(backend,v60.short,scorer,pairs,base["rows"],LIMIT)
                        origin = "measured_same_group"
                    atomic(filename,dict(ids=ids,seed=seed,anchor=digest,rows=results,physical=physical,seconds=timing,origin=origin))
                saved = read(filename)
                assert (saved["ids"],saved["seed"],saved["anchor"])==(ids,seed,digest)
                assert saved["physical"]==physical
                assert saved["origin"] in {"previous_natural_end","retained_same_group","repaired_same_group","measured_same_group"}
                assert (saved["origin"]=="previous_natural_end")== (not physical)
                actual = set()
                for i,(qid,row,short,mid,long,baseline) in enumerate(zip(ids,base["rows"],block["continuations"]["224"],
                        saved["rows"],block["continuations"]["512"],reconcile(base,tokenizer),strict=True)):
                    key = qid,seed
                    assert key==(row["id"],row["seed"]) and key not in visited
                    visited.add(key)
                    assert (short is None)==(mid is None)==(long is None)==((row["answer"] or {}).get("finish_reason")!="length")
                    if mid is None:
                        continue
                    audit_attempt(mid,questions[qid],tokenizer)
                    if not physical:
                        assert ended_before_cap(long)
                        assert mid==long
                    else:
                        actual.add(i)
                    if short["complete"] and short["finish"]!="length":
                        assert (short["choice"],short["generated"])==(mid["choice"],mid["generated"])
                    assert short["generated"]<=mid["generated"]<=long["generated"]
                    assert short["submitted"]==mid["submitted"]==long["submitted"]
                    costs = [account(row,r,baseline[2])[1] for r in (short,mid,long)]
                    for cap,(hit,generated,submitted) in zip((224,320,512),costs,strict=True):
                        totals[seed][cap].update(n=1,correct=int(hit),generated=int(generated),submitted=int(submitted))
                    manifest["capped"] += 1
                assert sorted(actual)==saved["physical"]
                manifest["physical"] += len(actual)
                if saved["origin"]=="measured_same_group":
                    manifest["new_physical"] += len(actual)
                else:
                    manifest["retained_physical"] += len(actual)
                manifest["reused"] = manifest["capped"]-manifest["physical"]
                totals[seed]["physical"].update(n=len(actual))
                seconds[seed].update(saved["seconds"])
                hashes[name] = portable_voc.hash_file(filename)
                manifest.update(states=len(visited),updated=utc())
                atomic(status,manifest)
                print(json.dumps({k:manifest[k] for k in ("states","capped","physical","reused","new_physical","errors")}),flush=True)
            assert len(hashes)==122 and visited=={(key,seed) for key in questions for seed in seeds}
            for seed,(capped,physical) in EXPECTED.items():
                assert (totals[seed][LIMIT]["n"],totals[seed]["physical"]["n"])==(capped,physical)
            atomic(output/"AUDIT.json",dict(registration=protocol,batches=hashes,states=970,by_seed=totals,
                physical=manifest["physical"],reused=manifest["reused"],component_seconds=seconds,
                retained_physical=manifest["retained_physical"],new_physical=manifest["new_physical"],
                scope="Exposed 485 development questions only. Use the original capped group for any "
                "batch needing inference. Reuse the old longer action only when every capped row in "
                "that batch naturally finished before 320. Compatible measurements from the first "
                "attempt remain valid. Costs include the paid original draft and any readout. "
                "Component seconds cover physical extra-320 measurements in this comparison."))
            manifest["status"] = "complete"
        except BaseException as error:
            manifest.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            manifest["updated"] = utc()
            atomic(status,manifest)


if __name__=="__main__":
    run(Path(sys.argv[1]))
