"""Physically verify a qualifying frozen checkpoint policy on existing development questions."""

import fcntl
from pathlib import Path
import sys

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm, read
from mmlupro_cap_checkpoint_live import EXTEND, collect, early_choice
from mmlupro_cap_checkpoint_routing import NAME as ROUTING
from mmlupro_fresh_confirmation import candidate_files, commit_pair
from mmlupro_initial_cap_checkpoint import checkpoint, controls
from mmlupro_route_confirmation import BATCH, REG, SEEDS
import portable_voc


def select_batches(root, weights):
    """Choose the earliest batch per seed that exercises an early action, when available."""
    _,questions,seeds,controls_iter = controls(root,"477")
    gate = weights["folds"]["0"]["early"]
    categories = weights["categories"]
    fallback,exercise = {},{}
    for name,ids,seed,short,long,_ in controls_iter:
        if seed in exercise or len(ids)!=BATCH:
            continue
        expected = [early_choice(gate,questions[key],a["answer"],categories) if checkpoint(a,b) else None
                    for key,a,b in zip(ids,short["rows"],long["rows"],strict=True)]
        batch = dict(ids=ids,seed=seed,source_batch=name,archived_checkpoint_actions=expected)
        fallback.setdefault(seed,batch)
        if any(action not in (None,EXTEND) for action in expected):
            exercise[seed] = batch
    assert set(fallback)==set(seeds)==set(SEEDS)
    if not exercise:
        raise ValueError("Frozen candidate does not exercise an early action on either development seed.")
    return questions,{seed:exercise.get(seed,fallback[seed]) for seed in seeds}


def verified_candidate(root):
    folder = root/ROUTING
    result_path = folder/"WITH_MEASURED_384.json"
    report = read(result_path)
    proof = report["weight_export"]
    if not proof["candidate_exported"]:
        return None
    candidate = folder/"candidate"
    audit = read(candidate/"AUDIT.json")
    runtime_hash = portable_voc.hash_file(Path(collect.__code__.co_filename))
    assert audit["exported_runtime_sha256"]==runtime_hash and audit["held_assessment_ready"]
    assert set(audit["held_scoring"])==set(map(str,SEEDS))
    assert all(row["n"]==477 and row["delta_pp"]>=.10 and row["generated_saving_pct"]>=50
               for row in audit["held_scoring"].values())
    assert proof["weights"]==audit["products"]
    for name,digest in proof["weights"].items():
        assert portable_voc.hash_file(candidate/name)==digest
    return candidate,runtime_hash,portable_voc.hash_file(result_path)


def run(root):
    portable_voc.bridge()
    candidate_data = verified_candidate(root)
    if candidate_data is None:
        print("No candidate passed the expanded development criteria. Metal preflight was not started.",flush=True)
        return
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    candidate,runtime_hash,report_hash = candidate_data
    weights_path = candidate/"FULL_DEV_WEIGHTS.json"
    weight_hash = portable_voc.hash_file(weights_path)
    weights = read(weights_path)
    questions,batches = select_batches(root,weights)
    registration = portable_voc.hash_file(REG)
    cfg = portable_voc.verify_inputs(REG,registration)
    output = candidate/"runtime-preflight"
    output.mkdir(exist_ok=True)
    status_path = output/"manifest.json"
    binding = dict(candidate_sha256=weight_hash,live_runner_sha256=runtime_hash,
        development_registration=registration,development_report_sha256=report_hash,
        runner_sha256=portable_voc.hash_file(Path(__file__)))
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(status_path) if status_path.exists() else dict(binding=binding,started=utc(),batches={})
        assert prior["binding"]==binding
        if prior.get("status")=="complete":
            assert all(portable_voc.hash_file(output/name)==digest for name,digest in prior["batches"].items())
            candidate_files(root,candidate,Path(collect.__code__.co_filename))
            return
        hashes = prior["batches"]
        state = dict(binding=binding,batches=hashes,started=prior["started"],states=0,target=2*BATCH,
                     status="running",errors=0)
        atomic(status_path,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,cfg)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(questions)
            scorer = load_score_module(portable_voc.source_path(cfg["scorer_path"]))
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(BATCH)])
            checks = {}
            for slot,(seed,selected) in enumerate(batches.items()):
                ids = selected["ids"]
                pairs = [(bank[key],seed) for key in ids]
                subjects = [{f:questions[key][f] for f in ("question","category")} for key in ids]
                order = ["original70","candidate"] if slot==0 else ["candidate","original70"]
                expected = dict(ids=ids,seed=seed,order=order,registration=binding)
                name = f"{seed}.json"

                def measure(arm):
                    if arm=="original70":
                        return baseline(backend,q,v60,pairs)
                    return collect(backend,q,v60,cfg,scorer,pairs,subjects,weights,0)

                hashes[name] = commit_pair(output/name,expected,hashes.get(name),measure,bank,parent.regrade,atomic)
                stored = read(output/name)
                costs = {}
                for arm,result in stored["arms"].items():
                    hits,cost,actions,_ = check_arm(result,ids,seed,arm,bank,parent.regrade)
                    costs[arm] = dict(**cost,n=len(hits),correct=sum(hits),
                                      total=cost["generated"]+cost["submitted"],actions=actions)
                actual = [row.get("checkpoint_action") for row in stored["arms"]["candidate"]["rows"]]
                mismatches = sum(a!=b for a,b in zip(actual,selected["archived_checkpoint_actions"],strict=True))
                checks[seed] = dict(source=selected["source_batch"],order=order,costs=costs,
                    checkpoint_mismatches=mismatches,early_actually_issued=sum(x not in (None,EXTEND) for x in actual))
                state.update(states=state["states"]+len(ids),updated=utc())
                atomic(status_path,state)
            assert state["states"]==state["target"] and len(hashes)==len(SEEDS)
            artifact = dict(**binding,checks=checks,finished=utc(),scope="Prespecified exposed development "
                "batches. Verify frozen choices with the actual backend and meter both policies end-to-end. "
                "This runtime smoke test does not estimate independent accuracy or performance.")
            if any(check["checkpoint_mismatches"] for check in checks.values()) or not any(
                    check["early_actually_issued"] for check in checks.values()):
                atomic(output/"RUNTIME_DIAGNOSTIC.json",artifact)
                raise ValueError("Physical checkpoint actions differ from the archived-development preflight.")
            atomic(candidate/"RUNTIME_CHECK.json",artifact)
            candidate_files(root,candidate,Path(collect.__code__.co_filename))
            state["status"]="complete"
            print("Verified the frozen checkpoint policy on Metal development batches.",flush=True)
        except BaseException as exc:
            state.update(status="interrupted",errors=1,detail=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            state["updated"]=utc()
            atomic(status_path,state)


if __name__=="__main__":
    run(Path(sys.argv[1]))
