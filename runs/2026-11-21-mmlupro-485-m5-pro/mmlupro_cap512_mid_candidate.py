"""Export the qualifying continuation policy and verify it on physical development batches."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_cap512_frozen_gate import fit_gate,predict
from mmlupro_cap512_joint_routing import INDEPENDENT
from mmlupro_cap512_live_gate import collect
from mmlupro_cap512_mid_resume_routing import NAME as ROUTING,append_mid
from mmlupro_cap512_pooled_freeze import fit_pooled_gate
from mmlupro_cap512_pooled_risk import continuation_risks
from mmlupro_cap512_raw_readout import NAME as RAW,load_raw_panel
from mmlupro_cap512_residual_routing import evaluate
from mmlupro_cap512_retry_risk import PENALTIES,add_categories,separate_risks
from mmlupro_fresh_confirmation import candidate_files,commit_pair
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_route_confirmation import BATCH,REG,SEEDS
from mmlupro_v60_submitted_audit import read
import portable_voc


NAME = "mmlupro-cap512-mid-candidate-development"
CASE = "up_to_320"


def export(root):
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    result_path = root/ROUTING/"AUDIT.json"
    report = read(result_path)
    prior = report["results"][CASE]
    assert (prior["cap"],prior["calibration_original70_pct"],prior["batch_long_limit"])==(320,50,None)
    captured = read(root/RAW/"ACQUISITION.json")
    _,_,keys,initial,values,_ = load_raw_panel(root,captured)
    design,early,ledger,legal,original,folds,seeds = values
    labels,ledger,allowed = append_mid(root,keys,initial,ledger,legal)
    for i,label in enumerate(labels[1:],1):
        if int(label.rsplit("_",1)[-1])>320:
            allowed[:,i] = False
    names = (*labels,*INDEPENDENT)
    training_roster = REG.with_name("cohort477.jsonl")
    capped,categories = add_categories(early,keys,training_roster)
    uncapped,_ = add_categories(design,keys,training_roster)
    trace,settings = {},{}
    result = evaluate(design,capped,ledger,allowed,original,folds,seeds,None,
        continuation_penalties=PENALTIES,joint_continuation_predictor=continuation_risks(ledger,labels),
        restart_panel=(uncapped,ledger,allowed),restart_predictor=separate_risks(ledger[:,0,0],True),
        restart_penalties=PENALTIES,actions=names,continuation_labels=labels,
        replay_trace=trace,full_calibration=settings)
    assert json.loads(json.dumps(result))==prior["result"]
    assessment = result["residual_correction"]
    assert set(assessment)==set(SEEDS)
    ready = all(v["delta_pp"]>=.10 and v["remaining_generated_tokens"]>=0 for v in assessment.values())
    if not ready:
        raise ValueError("The 320 continuation did not meet both development gates.")

    def fit(train, config):
        return dict(continuation=fit_pooled_gate(capped,ledger,allowed,train,labels,config["continuation"]),
            restart=fit_gate(uncapped,ledger,allowed,train,names,range(len(labels),len(names)),config["restart"]),
            training_roster_sha256=sha256(json.dumps([keys[i] for i in train]).encode()).hexdigest())

    models = json.loads(json.dumps({f:fit(np.flatnonzero(folds!=f),c) for f,c in result["folds"].items()}))
    final = fit(np.arange(len(keys)),settings)
    _,questions,_,pairs = controls(root,"477")
    lookup = {key:i for i,key in enumerate(keys)}
    decisions,smoke = {},{}
    for name,ids,seed,_,base,_ in pairs:
        full = []
        for qid,row in zip(ids,base["rows"],strict=True):
            key = qid,seed
            assert key not in decisions and key==(row["id"],row["seed"])
            i = lookup[key]
            options = frozenset(action for j,action in enumerate(names) if allowed[i,j])
            state = {"answer":row["answer"]} if allowed[i,1] else row
            held = predict(models[str(folds[i])],categories,questions[qid],state,options)
            assert held==names[trace["combined"][i]],(key,held,names[trace["combined"][i]])
            decisions[key] = held
            action = predict(final,categories,questions[qid],state,options)
            hit,generated,submitted = map(int,ledger[i,names.index(action)])
            full.append(dict(id=qid,action=action,correct=hit,generated=generated,submitted=submitted))
        if len(ids)==BATCH and seed not in smoke and any(a["action"].endswith("_320") for a in full):
            smoke[seed] = dict(ids=ids,source_batch=name,expected=full)
    assert decisions.keys()==set(keys) and len(decisions)==954 and smoke.keys()==set(SEEDS)
    folder = root/NAME
    folder.mkdir(exist_ok=True)
    weights = dict(schema=1,algorithm="cap512_pooled_mid_risk_v1",model=portable_voc.MODEL_SHA,
        q=portable_voc.Q_SHA,development_sha256=portable_voc.hash_file(training_roster),
        categories=categories,folds={"0":final},held_assessment_ready=True)
    products = {}
    for name,body in (("FULL_DEV_WEIGHTS.json",weights),("SMOKE_PLAN.json",smoke)):
        filepath = folder/name
        atomic(filepath,body)
        products[name] = portable_voc.hash_file(filepath)
    atomic(folder/"AUDIT.json",dict(states=954,case=CASE,held_assessment_ready=True,held_scoring=assessment,
        sources={**report["sources"],str(result_path.relative_to(root)):portable_voc.hash_file(result_path)},
        products=products,runner=portable_voc.hash_file(Path(__file__)),fully_fit_settings=settings,
        prediction_replay_states=len(decisions),scope="Development export. Eligibility, labels, risk and costs "
        "match the 320 cap replay. Serialized held-fold policies reproduce all 954 action choices. "
        "The full development weights have no independent result."))
    print("Exported the 320 continuation candidate and verified",len(decisions),"held actions.",flush=True)


def physical(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,parent

    folder = root/NAME
    audit,weights,plan = (read(folder/p) for p in ("AUDIT.json","FULL_DEV_WEIGHTS.json","SMOKE_PLAN.json"))
    assert audit["held_assessment_ready"] and all(portable_voc.hash_file(folder/f)==h for f,h in audit["products"].items())
    registration = portable_voc.hash_file(REG)
    cfg = portable_voc.verify_inputs(REG,registration)
    _,questions,_,_ = controls(root,"477")
    output = folder/"runtime-preflight"
    output.mkdir(exist_ok=True)
    runtime = Path(collect.__code__.co_filename)
    binding = dict(candidate_sha256=portable_voc.hash_file(folder/"FULL_DEV_WEIGHTS.json"),
        live_runner_sha256=portable_voc.hash_file(runtime),development_registration=registration,
        development_report_sha256=portable_voc.hash_file(folder/"AUDIT.json"))
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status = output/"manifest.json"
        previous = read(status) if status.exists() else dict(binding=binding,batches={},started=utc())
        assert previous["binding"]==binding
        hashes = dict(previous["batches"])
        if previous.get("status")=="complete":
            assert all(portable_voc.hash_file(output/file)==h for file,h in hashes.items())
            candidate_files(root,folder,runtime)
            return
        state = dict(binding=binding,batches=hashes,started=previous["started"],states=0,target=2*BATCH,status="running",errors=0)
        atomic(status,state)
        try:
            backend,q,bank = v60.gate.backend_for(REG,cfg)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(questions)
            scorer = load_score_module(portable_voc.source_path(cfg["scorer_path"]))
            prompt = backend.prepare("What is two plus three?")
            backend.generate_many([(prompt,24,103329+i,True) for i in range(BATCH)])
            checks = {}
            for i,seed in enumerate(SEEDS):
                sample = plan[str(seed)]
                ids = sample["ids"]
                pairs = [(bank[qid],seed) for qid in ids]
                subjects = [{field:questions[qid][field] for field in ("question","category")} for qid in ids]
                order = ["original70","candidate"] if i==0 else ["candidate","original70"]
                expected = dict(ids=ids,seed=seed,order=order,registration=binding)
                filename = f"{seed}.json"

                def measure(arm):
                    if arm=="original70":
                        return baseline(backend,q,v60,pairs)
                    return collect(backend,q,v60,cfg,scorer,pairs,subjects,weights,0)

                hashes[filename] = commit_pair(output/filename,expected,hashes.get(filename),measure,bank,parent.regrade,atomic)
                stored = read(output/filename)
                outcomes = {}
                for arm,result in stored["arms"].items():
                    hits,cost,actions,_ = check_arm(result,ids,seed,arm,bank,parent.regrade)
                    outcomes[arm] = dict(**cost,correct=sum(hits),n=len(hits),actions=actions)
                actual = stored["arms"]["candidate"]["rows"]
                predicted = sample["expected"]
                assert [r["id"] for r in actual]==[r["id"] for r in predicted]
                mismatches = Counter(field for field in ("action","correct") for a,b in zip(actual,predicted,strict=True)
                                     if a[field]!=b[field])
                expected_cost = {f:sum(r[f] for r in predicted) for f in ("generated","submitted")}
                delta = {f:outcomes["candidate"][f]-v for f,v in expected_cost.items()}
                checks[seed] = dict(source=sample["source_batch"],order=order,physical=outcomes,
                    expected_candidate_cost=expected_cost,candidate_cost_delta=delta,mismatches=mismatches,
                    new_actions=sum(a["action"].endswith("_320") for a in actual))
                state.update(states=state["states"]+len(ids),updated=utc())
                atomic(status,state)
            paper = dict(**binding,checks=checks,finished=utc(),
                scope="Actual backend smoke on one exposed 8-question batch per seed, each chosen to exercise "
                "the 320 continuation. This checks decisions and the token meter. Timings describe these "
                "batches and are not an independent efficacy estimate.")
            if not all(x["new_actions"] and not x["mismatches"] and not any(x["candidate_cost_delta"].values())
                       for x in checks.values()):
                atomic(output/"RUNTIME_DIAGNOSTIC.json",paper)
                raise ValueError("Physical 320-cap replay differs from the archived action, grade or token ledger.")
            atomic(folder/"RUNTIME_CHECK.json",paper)
            candidate_files(root,folder,runtime)
            state["status"] = "complete"
            print("Verified physical 320 continuation decisions, grades and token ledger for both seeds.",flush=True)
        except BaseException as error:
            state.update(status="interrupted",errors=1,detail=f"{type(error).__name__}: {error}")
            raise
        finally:
            state["updated"] = utc()
            atomic(status,state)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=("export","smoke"))
    args = parser.parse_args()
    if args.mode=="export":
        export(args.root)
    else:
        physical(args.root)
