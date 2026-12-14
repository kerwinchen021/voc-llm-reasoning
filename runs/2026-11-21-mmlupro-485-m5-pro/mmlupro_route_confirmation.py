"""Run a frozen MathBench-developed compute policy on the untouched MMLU-Pro cohort."""

from collections import defaultdict
import fcntl
import json
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mathbench_transfer_fit import features
from mathbench_v60_confirmation import REG as DEV_REG
import portable_voc


ROOT = portable_voc.PROJECT / "mmlupro-v60-choice-route-confirmation"
REG = ROOT / "REGISTRATION.json"
RESERVED = portable_voc.PROJECT / "mmlupro-additional-scalar-forms-v1"
SEEDS = (103303,103307)
ARMS = ("original70","choice_route")
BATCH = 8


def register(durable):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from voc_baseline.grading import numeric_value

    if REG.exists():
        raise FileExistsError(REG)
    raw = RESERVED/"cohort477.jsonl"
    reserved = RESERVED/"EXPOSURE_AUDIT.json"
    exposure = json.loads(reserved.read_text())
    if exposure["model_run"] or exposure["cohort_sha256"] != portable_voc.hash_file(raw):
        raise ValueError("The reserved set differs from its exposure record")
    for name in ("author-test.parquet","author-validation.parquet"):
        path = Path("outputs/pinned-mmlu-pro")/name
        if portable_voc.hash_file(path) != exposure["source_sha256"][str(path)]:
            raise ValueError(f"Author data checksum failed for {name}")
    records = list(map(json.loads,raw.read_text().splitlines()))
    ids = [r["id"] for r in records]
    assert len(set(ids))==len(ids)==exposure["questions"]==477
    dev = portable_voc.verify_inputs(DEV_REG,portable_voc.hash_file(DEV_REG))
    assert not set(ids)&set(dev["ids"])
    for old in (portable_voc.MATH,portable_voc.CROSS):
        earlier = portable_voc.verify_inputs(old,portable_voc.hash_file(old))
        assert not set(ids)&set(earlier["ids"])
    for record in records:
        shown = options(record["question"])
        values = {numeric_value(o) for o in shown}
        assert len(shown)==len(values)==len(record["author_options"])
        assert numeric_value(record["answer"]) in values
    frozen = Path("mathbench_transfer_fit.json")
    policy = json.loads(frozen.read_text())
    assert policy["nested_crossfit_development"]["passes_both_seeds"]
    assert policy["dev_audit_sha256"]==portable_voc.hash_file(durable/"mathbench-v60-confirmation"/"AUDIT.json")
    assert policy["dev_readout_audit_sha256"]==portable_voc.hash_file(durable/"mathbench-late-choice-development"/"AUDIT.json")
    ROOT.mkdir(exist_ok=True)
    cohort = ROOT/raw.name
    shutil.copyfile(raw,cohort)
    scorer = ROOT/"numeric_checkpoint_development.py"
    shutil.copyfile(durable/scorer.name,scorer)
    run_path, controller = ROOT/"run.json",ROOT/"controller.json"
    run = json.loads(DEV_REG.with_name("run.json").read_text())
    run.update(name=ROOT.name,seeds=SEEDS)
    run["data"]["path"] = cohort.name
    run_path.write_text(json.dumps(run,indent=2)+"\n")
    shutil.copyfile(DEV_REG.with_name("controller.json"),controller)
    receipt = {
        "created":utc(),"ids":ids,"seeds":SEEDS,"arms":ARMS,
        "original":dev["original"],"phase":dev["phase"],"locked_v60_arm":dev["locked_v60_arm"],
        "hypothesis":"A question-only selector between Original70 and v60 with a numeric-choice repair preserves both-seed accuracy with half the generated token cost on unseen numerical MMLU-Pro questions.",
        "criteria":"At least +0.10 percentage points accuracy and at least 50% fewer generated tokens per seed; report submitted input, complete accounting, total wall, paired confidence intervals and forecast WAPE.",
        "clock":"Randomize arms within the same question/seed batch. Budget and time include routing and scored readout inference.",
        "readout":"After v60, for choice questions with an existing repair or a response outside the option set, score each option from the identical original v60 context with an additive numeric cue. Use length-normalized log probability. Charge the chosen output conservatively, and count all scored inputs as submitted.",
        "data_scope":exposure["scope"],"policy_path":str(frozen),"scorer_path":str(scorer),
        "sha256":{str(p):portable_voc.hash_file(Path(p)) for p in [
            cohort,raw,reserved,run_path,controller,frozen,scorer,DEV_REG,
            Path(__file__).name,Path("mathbench_transfer_fit.py"),Path("mathbench_route_development.py"),
            Path("mathbench_choice_readout.py"),Path("mathbench_late_route.py"),
            v60.FROZEN,Path(v60.__file__),Path(v60.short.__file__),Path(v60.gate.__file__),
            Path(dev["original"]["path"]),Path("work/short-path-mlx.py"),Path("work/p12-mlx-backend.py"),
        ]},
    }
    REG.write_text(json.dumps(receipt,indent=2)+"\n")
    print("Registered untouched cohort",len(ids),"SHA-256",portable_voc.hash_file(REG),flush=True)


def options(question):
    return question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")


def forecasts(records, ids, frozen):
    x = np.stack([features(records[q]) for q in ids])
    design = np.column_stack((np.ones(len(x)),(x-np.asarray(frozen["mean"]))/frozen["scale"]))
    values = design@np.asarray(frozen["weights"])
    ratios = values[:,0]/np.maximum(100,values[:,1])
    cut = frozen["cutoff"]
    return [(bool(cut is not None and ratio>=cut), max(1.,v[2]), max(1.,v[3]))
            for ratio,v in zip(ratios,values,strict=True)]


def late_choice(backend, short, batch, states, rows, scorer):
    from voc_baseline.grading import extract_answer, numeric_value

    queue, slots = [], []
    for i,(row,(problem,_)) in enumerate(zip(rows,batch,strict=True)):
        answer = row["answer"]
        if not answer:
            continue
        offered = options(problem.question)
        values = {numeric_value(value) for value in offered}
        try:
            inside = numeric_value(extract_answer(row["accepted"]) or "") in values
        except ValueError:
            inside = False
        if inside and row["route"]!="repair":
            continue
        generated = answer["token_ids"][:-1] if answer["finish_reason"]=="eos" else answer["token_ids"]
        suffix = backend.encode("\n\nChoose the listed numerical value most supported by the work above. Final answer: "+r"\boxed{")
        prompt = short.complete_state_input(backend,states[i])+generated+suffix
        option_tokens = [backend.encode(o+"}") for o in offered]
        queue.append((prompt,option_tokens,offered,0))
        slots.append(i)
    submitted, generated = 0, 0
    for i,case,(value,margin,selected_cost) in zip(slots,queue,scorer(backend,queue),strict=True):
        row = rows[i]
        prompt, option_tokens, _, _ = case
        emitted = r"\boxed{"+value+"}"
        actual_inputs = len(prompt)+len(option_tokens)*(max(map(len,option_tokens))-1)
        row["late_readout"] = {
            "result":emitted,"margin":margin,"submitted":actual_inputs,
            "selected_output_charge":selected_cost,
        }
        row.update(accepted=emitted,correct=short.score(batch[i][0],emitted))
        row["ledger"]["readout_selected_output_charge"] = selected_cost
        row["output_tokens"] += selected_cost
        submitted += actual_inputs
        generated += selected_cost
    return submitted,generated


def collect(out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,lock)
    frozen = read(Path(plan["policy_path"]))
    scorer = load_score_module(Path(plan["scorer_path"]))
    records = {r["id"]:r for r in map(json.loads,(ROOT/"cohort477.jsonl").read_text().splitlines())}
    out.mkdir(parents=True,exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    manifest = out/"manifest.json"
    with (out/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        backend, router, bank = v60.gate.backend_for(REG,plan)
        assert set(plan["ids"])==set(bank)==set(records)
        info = read(manifest) if manifest.exists() else {"started":utc(),"registration":lock}
        assert info["registration"]==lock
        info.update(status="running",errors=0,states=0,target=2*len(bank),model=backend.metadata)
        atomic(manifest,info)
        warm = backend.prepare("What is two plus three?")
        try:
            backend.generate_many([(warm,24,103309+i,True) for i in range(BATCH)])
            for pos in range(0,len(bank),BATCH):
                ids = plan["ids"][pos:pos+BATCH]
                for seed in SEEDS:
                    destination = out/"batches"/f"{pos//BATCH:03}-{seed}.json"
                    if not destination.exists():
                        batch = [(bank[q],seed) for q in ids]
                        order = list(ARMS)
                        random.Random(derived_seed(seed,",".join(ids),ROOT.name)).shuffle(order)
                        arms = {}
                        for arm in order:
                            meter = RequestLedger(backend)
                            start = perf_counter()
                            predictions = forecasts(records,ids,frozen)
                            extra_inputs, extra_charged = 0,0
                            if arm=="original70":
                                rows = v60.short.original(meter,router,batch)
                                for row,(_,baseline,_) in zip(rows,predictions,strict=True):
                                    row.update(policy_route="original70",generated_forecast=baseline)
                            else:
                                rows = [None]*len(batch)
                                slow = [i for i,value in enumerate(predictions) if value[0]]
                                quick = [i for i,value in enumerate(predictions) if not value[0]]
                                if slow:
                                    for i,row in zip(slow,v60.short.original(meter,router,[batch[j] for j in slow]),strict=True):
                                        row.update(policy_route="original70",generated_forecast=predictions[i][1])
                                        rows[i] = row
                                if quick:
                                    cheap = [batch[i] for i in quick]
                                    states = v60.checkpoint(meter,cheap,64)
                                    answers = v60.decode(meter,cheap,states,0.,v60.FIRST_CAP,plan["phase"])
                                    fast = v60.candidate(meter,router,cheap,states,answers,plan["locked_v60_arm"])
                                    extra_inputs,extra_charged = late_choice(backend,v60.short,cheap,states,fast,scorer)
                                    for i,row in zip(quick,fast,strict=True):
                                        row.update(policy_route="v60",generated_forecast=predictions[i][2])
                                        rows[i] = row
                            wall = perf_counter()-start
                            generated = meter.generated+extra_charged
                            assert sum(row["output_tokens"] for row in rows)==generated
                            arms[arm] = dict(rows=rows,generated=generated,
                                             submitted=meter.submitted+extra_inputs,wall=wall,
                                             readout_submitted=extra_inputs,readout_charged=extra_charged)
                        atomic(destination,dict(ids=ids,seed=seed,order=order,registration=lock,arms=arms))
                    existing = read(destination)
                    assert (existing["ids"],existing["seed"],existing["registration"])==(ids,seed,lock)
                    info["states"] += len(ids)
                    atomic(manifest,info)
                    print(json.dumps({k:info[k] for k in ("states","target","errors")}),flush=True)
            info["status"] = "complete"
            info.pop("error",None)
        except BaseException as error:
            info.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
            raise
        finally:
            info["updated"] = utc()
            atomic(manifest,info)
    audit(out)


def audit(out):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent, read
    from voc_baseline.data import load_problems
    from voc_controller.pipeline import settings

    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG,lock)
    info = read(out/"manifest.json")
    assert info["status"]=="complete" and info["errors"]==0 and info["target"]==info["states"]==954
    cfg,_ = settings(ROOT/"controller.json")
    bank = {q.id:q for q in load_problems(cfg.data)[0]}
    records = {r["id"]:r for r in map(json.loads,(ROOT/"cohort477.jsonl").read_text().splitlines())}
    sums = defaultdict(lambda:np.zeros(10))
    category = defaultdict(lambda:[0,0])
    hashes, paired = {}, []
    slow_baseline_agreement = [0,0]
    for pos in range(0,len(bank),BATCH):
        ids = plan["ids"][pos:pos+BATCH]
        block = []
        for seed in SEEDS:
            file = out/"batches"/f"{pos//BATCH:03}-{seed}.json"
            hashes[file.name] = portable_voc.hash_file(file)
            saved = read(file)
            assert (saved["ids"],saved["seed"],saved["registration"])==(ids,seed,lock)
            paired_seed = []
            baseline_raw = dict(zip(ids,saved["arms"]["original70"]["rows"],strict=True))
            for arm in ARMS:
                stage = saved["arms"][arm]
                hit, absolute_error, routed_original, readouts = 0,0.,0,0
                charged_out, readout_in = 0,0
                for q,row in zip(ids,stage["rows"],strict=True):
                    assert (row["problem_id"],row["seed"])==(q,seed)
                    if row["policy_route"]=="original70":
                        correct,used = parent.regrade(row,bank[q])
                        assert used==row["output_tokens"]
                        routed_original += 1
                        if arm!="original70":
                            slow_baseline_agreement[0] += int(correct==baseline_raw[q]["correct"])
                            slow_baseline_agreement[1] += 1
                    else:
                        correct = int(v60.short.score(bank[q],row["accepted"]))
                    assert correct==row["correct"] and sum(row["ledger"].values())==row["output_tokens"]
                    if row.get("late_readout"):
                        readouts += 1
                        charged_out += row["late_readout"]["selected_output_charge"]
                        readout_in += row["late_readout"]["submitted"]
                    hit += correct
                    absolute_error += abs(row["generated_forecast"]-row["output_tokens"])
                    strata = category[seed,arm,records[q]["category"]]
                    strata[0] += correct
                    strata[1] += 1
                assert charged_out==stage["readout_charged"] and readout_in==stage["readout_submitted"]
                assert stage["generated"]==sum(row["output_tokens"] for row in stage["rows"])
                stats = [len(ids),hit,stage["generated"],stage["submitted"],stage["wall"],
                         absolute_error,routed_original,readouts,charged_out,readout_in]
                sums[seed,arm] += stats
                paired_seed.append(stats[:5])
            block.append(paired_seed)
        paired.append(block)

    def report(values):
        n,hit,out_tokens,submitted,wall,error,slow,readout,charged,ri = values
        return dict(questions=int(n),correct=int(hit),accuracy_pct=100*hit/n,
                    generated_per_question=out_tokens/n,physical_generated_per_question=(out_tokens-charged)/n,
                    submitted_per_question=submitted/n,total_per_question=(out_tokens+submitted)/n,
                    seconds_per_question=wall/n,generated_forecast_wape_pct=100*error/out_tokens,
                    routed_original70=int(slow),readouts=int(readout),readout_submitted=int(ri))

    seeds = {s:{a:report(sums[s,a]) for a in ARMS} for s in SEEDS}
    packed = np.array(paired)
    rng = np.random.default_rng(103313)
    sample = rng.integers(len(packed),size=(20000,len(packed)))
    blocks = packed[sample].sum(axis=1)
    variants = np.concatenate((blocks,blocks.sum(axis=1,keepdims=True)),axis=1)
    interval = 100*(variants[:,:,1,1]-variants[:,:,0,1])/variants[:,:,0,0]

    def delta(baseline, candidate):
        return dict(accuracy_delta_pp=100*(candidate[1]-baseline[1])/baseline[0],
                    generated_saving_pct=100*(1-candidate[2]/baseline[2]),
                    total_saving_pct=100*(1-(candidate[2]+candidate[3])/(baseline[2]+baseline[3])),
                    elapsed_saving_pct=100*(1-candidate[4]/baseline[4]))

    comparisons = {s:delta(*(sums[s,a] for a in ARMS)) for s in SEEDS}
    pooled = delta(*(sum(sums[s,a] for s in SEEDS) for a in ARMS))
    audit_result = {
        "by_seed":seeds,"comparisons_vs_original70":comparisons,"pooled":pooled,
        "paired_accuracy_interval95_pp":dict(zip((*SEEDS,"pooled"),np.quantile(interval,[.025,.975],axis=0).T.tolist())),
        "pass_both_seeds":all(m["accuracy_delta_pp"]>=.1 and m["generated_saving_pct"]>=50 for m in comparisons.values()),
        "slow_route_baseline_correctness_agreement":slow_baseline_agreement,
        "category_correct_and_questions":{"|".join(map(str,k)):v for k,v in category.items()},
        "verified_batches":hashes,
    }
    atomic(out/"AUDIT.json",audit_result)
    print(json.dumps({k:v for k,v in audit_result.items() if k!="verified_batches"},indent=2))


if __name__=="__main__":
    mode, path = sys.argv[1],Path(sys.argv[2])
    {"register":register,"collect":collect,"audit":audit}[mode](path)

