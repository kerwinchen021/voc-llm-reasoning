"""Freeze a new candidate and execute the planned matched evaluation of the fresh panels."""

import argparse
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline, environment
from mmlupro_fresh_confirmation_audit import audit, check_arm, checked_receipt, read
from mmlupro_fresh_panel_preflight import ARMS, NAME as PREFLIGHT, PANELS, batch_plan
from mmlupro_route_confirmation import BATCH, REG, SEEDS
import portable_voc
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems


def candidate_files(root, folder, runtime):
    weights = folder/"FULL_DEV_WEIGHTS.json"
    development = folder/"AUDIT.json"
    runtime_check = folder/"RUNTIME_CHECK.json"
    report,data,physical = map(read,(development,weights,runtime_check))
    weight_hash,runtime_hash = map(portable_voc.hash_file,(weights,runtime))
    assert report["products"][weights.name]==physical["candidate_sha256"]==weight_hash
    assert physical["live_runner_sha256"]==runtime_hash
    assert (data["model"],data["q"])==(portable_voc.MODEL_SHA,portable_voc.Q_SHA)
    assert data["development_sha256"]==portable_voc.hash_file(REG.with_name("cohort477.jsonl"))
    assert set(data["folds"])=={"0"}
    expected = {str(seed):477 for seed in SEEDS}
    if data["algorithm"]=="prompt_batch_budget_v1":
        cross = portable_voc.CROSS
        assert data["cross_development_sha256"]==portable_voc.hash_file(cross.with_name("cohort485.jsonl"))
        cross_registration = physical["development_registrations"]["485"]
        cross_plan = portable_voc.verify_inputs(cross,cross_registration)
        expected.update({str(seed):485 for seed in cross_plan["seeds"]})
        assert len(expected)==4 and report["prediction_replay_states"]==1924
        assert data["sklearn_version"]==version("scikit-learn")
        assert physical["development_report_sha256"]==portable_voc.hash_file(development)
        assert all(portable_voc.hash_file(Path(p))==h for p,h in physical["runtime_dependencies"].items())
        raw = folder/"runtime-preflight"
        assert all(portable_voc.hash_file(raw/name)==h for name,h in physical["batches"].items())
        smoke = read(raw/"manifest.json")
        assert (smoke["status"],smoke["errors"],smoke["receipts"])==("complete",0,physical["batches"])
        assert physical["verified_entry_actions"]==smoke["states"]==smoke["target"]
    assert report["states"]==sum(expected.values())
    assert set(report["held_scoring"])==set(physical["checks"])==set(expected)
    ready = all(row["n"]==expected[seed] and row["delta_pp"]>=.10 and row["generated_saving_pct"]>=50
                for seed,row in report["held_scoring"].items())
    if not (ready and report["held_assessment_ready"] and data["held_assessment_ready"]):
        raise ValueError("The candidate has not met both development gates.")
    previous = root/"mmlupro-cap512-independent-847"
    old_plan,old_result = (read(previous/name) for name in ("REGISTRATION.json","INDEPENDENT_RESULT.json"))
    old_weight = portable_voc.hash_file(previous/old_plan["weights"])
    assert any(Path(name).name==old_plan["weights"] and digest==old_weight
               for name,digest in old_plan["artifacts"].items())
    if not old_result["pass_both_seeds"] and old_weight==weight_hash and runtime_hash in old_plan["artifacts"].values():
        raise ValueError("This exact runtime and weight pair already failed a completed independent evaluation.")
    return dict(weights=weights,runtime=runtime,development_audit=development,runtime_preflight=runtime_check)


def verify_schedule(root, plan):
    assert plan["model_run"] is False and (plan["seeds"],plan["arms"],plan["batch_size"])==(
        list(SEEDS),list(ARMS),BATCH)
    assert (plan["accuracy_delta_min_pp"],plan["generated_saving_min_pct"])==(.10,50)
    assert plan["original70_sha256"]==portable_voc.Q_SHA
    for filename,field in (("tokenizer.json","tokenizer_sha256"),
                           ("tokenizer_config.json","tokenizer_config_sha256"),
                           ("config.json","model_config_sha256")):
        assert portable_voc.hash_file(portable_voc.MODEL.with_name(filename))==plan[field]
    assert set(plan["panels"])=={name for name,*_ in PANELS}
    for name,n,seal,role in PANELS:
        panel = plan["panels"][name]
        assert (panel["questions"],panel["cohort_sha256"],panel["role"])==(n,seal,role)
        cohort = root/panel["cohort"]
        assert portable_voc.hash_file(cohort)==seal
        exposure = cohort.with_name("EXPOSURE_AUDIT.json")
        assert portable_voc.hash_file(exposure)==panel["exposure_sha256"]
        rows = list(map(json.loads,cohort.read_text().splitlines()))
        expected = json.loads(json.dumps(batch_plan(name,rows)))
        assert expected==panel["schedule"] and panel["states"]==len(rows)*len(SEEDS)


def register(root, folder, runtime, output):
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    candidate = candidate_files(root,folder,runtime)
    candidate_hashes = {kind:portable_voc.hash_file(path) for kind,path in candidate.items()}
    panel_plan = root/PREFLIGHT/"PANEL_PLAN.json"
    plan = read(panel_plan)
    verify_schedule(root,plan)
    seal = portable_voc.hash_file(REG)
    dev = portable_voc.verify_inputs(REG,seal)
    scorer = portable_voc.source_path(dev["scorer_path"])
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging)/"registration"
        staged.mkdir(mode=0o700)
        artifacts = {}

        def copy(source,name):
            target = staged/name
            target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            target.chmod(0o600)
            digest = portable_voc.hash_file(target)
            assert digest==portable_voc.hash_file(source)
            artifacts[name] = digest
            return name

        copy(panel_plan,"PANEL_PLAN.json")
        for panel in plan["panels"].values():
            relative = Path(panel["cohort"])
            copy(root/relative,str(relative))
            exposure = relative.with_name("EXPOSURE_AUDIT.json")
            copy(root/exposure,str(exposure))
        candidate = {kind:copy(path,f"candidate/{kind}/{path.name}") for kind,path in candidate.items()}
        assert all(artifacts[name]==candidate_hashes[kind] for kind,name in candidate.items())
        copied_checks = read(staged/candidate["runtime_preflight"])
        assert copied_checks["candidate_sha256"]==artifacts[candidate["weights"]]
        assert copied_checks["live_runner_sha256"]==artifacts[candidate["runtime"]]
        scorer_name = copy(scorer,f"scorer/{scorer.name}")
        for path in (Path(__file__),REG,Path(baseline.__code__.co_filename),Path(audit.__code__.co_filename)):
            artifacts[str(path.resolve())] = portable_voc.hash_file(path)
        for name,digest in copied_checks.get("runtime_dependencies",{}).items():
            assert Path(name).is_absolute() and portable_voc.hash_file(Path(name))==digest
            artifacts[name]=digest
        atomic(staged/"REGISTRATION.json",dict(created=utc(),model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
            development_registration=seal,panel_plan_sha256=artifacts["PANEL_PLAN.json"],candidate=candidate,
            original=dev["original"],phase=dev["phase"],locked_v60_arm=dev["locked_v60_arm"],
            panels=list(plan["panels"]),scorer=scorer_name,artifacts=artifacts,environment=environment(),
            timing="Paired per seed and planned order. Each arm's end-to-end time excludes model load and warmup.",
            accounting="Charge submitted input, including repeated inputs and option scoring, and generated tokens. "
            "Report each source and seed separately."))
        staged.rename(output)


def commit_pair(path, expected, known_hash, perform, subjects, regrade, atomic):
    if known_hash is not None:
        saved = checked_receipt(path,known_hash)
    elif path.exists():
        saved = read(path)
    else:
        arms = {arm:perform(arm) for arm in expected["order"]}
        saved = {**expected,"arms":arms}
        for arm,result in arms.items():
            check_arm(result,expected["ids"],expected["seed"],arm,subjects,regrade)
        atomic(path,saved)
        return portable_voc.hash_file(path)
    assert all(saved[k]==value for k,value in expected.items()) and set(saved["arms"])==set(ARMS)
    for arm in ARMS:
        check_arm(saved["arms"][arm],expected["ids"],expected["seed"],arm,subjects,regrade)
    return portable_voc.hash_file(path)


def collect(output):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent

    path = output/"REGISTRATION.json"
    registration,plan = portable_voc.hash_file(path),read(path)
    for name,digest in plan["artifacts"].items():
        assert portable_voc.hash_file(output/name)==digest
    assert (plan["model"],plan["q"],plan["environment"])==(portable_voc.MODEL_SHA,portable_voc.Q_SHA,environment())
    dev = portable_voc.verify_inputs(REG,plan["development_registration"])
    frozen = checked_receipt(output/"PANEL_PLAN.json",plan["panel_plan_sha256"])
    verify_schedule(output,frozen)
    assert set(plan["panels"])==set(frozen["panels"])
    target = sum(v["states"] for v in frozen["panels"].values())
    manifest = output/"manifest.json"
    with (output/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(registration=registration,started=utc(),batches={})
        assert prior["registration"]==registration
        if prior.get("status")=="complete":
            atomic(output/"INDEPENDENT_VERIFIED.json",audit(output))
            return
        hashes = {name:dict(prior["batches"].get(name,{})) for name in plan["panels"]}
        state = dict(registration=registration,started=prior["started"],status="running",
                     states=0,target=target,errors=0,batches=hashes)
        atomic(manifest,state)
        try:
            runtime_path = output/plan["candidate"]["runtime"]
            spec = spec_from_file_location("voc_frozen_candidate",runtime_path)
            runtime = module_from_spec(spec)
            sys.modules[spec.name] = runtime
            spec.loader.exec_module(runtime)
            weights = read(output/plan["candidate"]["weights"])
            if "sklearn_version" in weights:
                assert version("scikit-learn")==weights["sklearn_version"]
            backend,q,_ = v60.gate.backend_for(REG,dev)
            assert q.sha256==portable_voc.Q_SHA
            scorer = load_score_module(output/plan["scorer"])
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(BATCH)])
            for name in plan["panels"]:
                panel = frozen["panels"][name]
                directory = output/"batches"/name
                directory.mkdir(exist_ok=True,parents=True)
                cohort = output/panel["cohort"]
                rows = list(map(json.loads,cohort.read_text().splitlines()))
                bank,_ = load_problems(DataConfig(source="jsonl",split="test",partition="all",limit=None,path=str(cohort)))
                indexed = {p.id:p for p in bank}
                assert len(indexed)==panel["questions"]
                for group in panel["schedule"]:
                    chosen = [rows[i] for i in group["offsets"]]
                    ids = [row["id"] for row in chosen]
                    subjects = [{field:row[field] for field in ("question","category")} for row in chosen]
                    for seed in SEEDS:
                        pairs = [(indexed[key],seed) for key in ids]
                        filename = f'{group["batch"]:03d}-{seed}.json'
                        expected = dict(ids=ids,seed=seed,order=group["order_by_seed"][str(seed)],registration=registration)

                        def perform(arm):
                            if arm=="original70":
                                return baseline(backend,q,v60,pairs)
                            return runtime.collect(backend,q,v60,plan,scorer,pairs,subjects,weights,0)

                        hashes[name][filename] = commit_pair(directory/filename,expected,hashes[name].get(filename),
                            perform,indexed,parent.regrade,atomic)
                        state.update(states=state["states"]+len(ids),updated=utc())
                        atomic(manifest,state)
                        print(json.dumps(dict(states=state["states"],target=target,panel=name,errors=0)),flush=True)
                assert len(hashes[name])==panel["paired_batches"]
            assert state["states"]==target
            atomic(output/"ACQUISITION.json",dict(registration=registration,batches=hashes,finished=utc()))
            state["status"]="complete"
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"]=utc()
            atomic(manifest,state)
        atomic(output/"INDEPENDENT_VERIFIED.json",audit(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    registration = modes.add_parser("register")
    for field in ("root","candidate","runtime","output"):
        registration.add_argument(field,type=Path)
    modes.add_parser("collect").add_argument("output",type=Path)
    args = parser.parse_args()
    if args.mode=="register":
        register(args.root,args.candidate,args.runtime,args.output)
    else:
        collect(args.output)
