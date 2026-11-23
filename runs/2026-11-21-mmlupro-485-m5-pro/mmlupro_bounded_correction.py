"""Measure fixed-cost VERIFY and RESTART on the same already-paid v60 outputs."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mathbench_route_development import fit_ridge, prefix_features
from mathbench_transfer_fit import features
from mmlupro_frozen_q_routing import q_features
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


ARMS = ("verify_proposal", "restart_short")
CAP = 96
PRICES = (None, 0., .0001, .00025, .0005, .001, .002, .004, .006)
PENALTIES = (20., 80., 240.)


def proposal(text, offered):
    from voc_baseline.grading import extract_answer, numeric_value

    try:
        numeric = numeric_value(extract_answer(text) or "")
        return next((choice for choice in offered if numeric_value(choice) == numeric), None)
    except ValueError:
        return None


def correction(backend, short, scorer, problems, rows, arm, seed):
    from voc_baseline.inference import derived_seed

    requests, cases, slots = [], [], []
    sampling = replace(backend.sampling, temperature=0.)
    for i, (problem, row) in enumerate(zip(problems, rows, strict=True)):
        offered = options(problem.question)
        answer = proposal(row["accepted"], offered)
        if arm == "verify_proposal" and answer is None:
            continue
        question = problem.question
        if arm == "verify_proposal":
            question += f" A provisional answer was {answer}. Check by calculation and correct it if needed."
        else:
            question += " Solve independently from the question."
        question += r" Give a short calculation, then put the matching numerical choice in \boxed{}."
        prompt = backend.prepare_control(question)
        requests.append((prompt, CAP, derived_seed(seed, problem.id, "bounded-correction-v1:" + arm), sampling))
        cases.append(offered)
        slots.append(i)

    start = perf_counter()
    draws = backend.generate_to_box(requests)
    results = [None] * len(rows)
    pending = []
    for idx, request, draw, offered in zip(slots, requests, draws, cases, strict=True):
        response = dict(submitted=len(request[0]), generated=len(draw.token_ids),
                        text=draw.text, choice=proposal(draw.text, offered), finish=draw.finish_reason)
        results[idx] = response
        if response["choice"] is None:
            tokens = draw.token_ids[:-1] if draw.finish_reason == "eos" else draw.token_ids
            cue = backend.encode("\n\nSelect the numerical choice justified by the calculation. Final answer: "+r"\boxed{")
            context = request[0] + tokens + cue
            choices = [backend.encode(o+"}") for o in offered]
            pending.append((response, (context, choices, offered, 0)))
    for (response, case), (choice, gap, charged) in zip(pending, scorer(backend,[v for _,v in pending]), strict=True):
        context, choices, _, _ = case
        response.update(choice=choice, margin=gap,
                        submitted=response["submitted"]+len(context)+len(choices)*(max(map(len,choices))-1),
                        generated=response["generated"]+charged)
    for i, response in enumerate(results):
        if response is not None:
            response["correct"] = int(short.score(problems[i], r"\boxed{" + response["choice"] + "}"))
    return results, perf_counter() - start


def evaluate(x, batch_folds, seeds, hit, output, extra_input, available, primary_hit, primary_gen, baseline):
    ids = np.arange(len(x))
    outcomes = np.column_stack((primary_hit, hit))
    target = np.c_[hit - primary_hit[:, None], output]
    current_final = np.zeros(len(x), dtype=int)
    control_final = np.zeros(len(x), dtype=int)
    picks = {}
    price_predictions = np.zeros(len(x))

    def select(pred, indices, price, mode):
        if price is None:
            return np.zeros(len(indices), dtype=int)
        vals = pred[:, :2] - price * np.maximum(16., pred[:, 2:])
        if mode == "restart_only":
            vals[:, 0] = -np.inf
        vals = np.where(available[indices], vals, -np.inf)
        return np.argmax(np.c_[np.zeros(len(indices)), vals], axis=1)

    def tally(chosen, indices, expected=None):
        report = {}
        paid = np.c_[np.zeros(len(x), dtype=int), output][indices, chosen]
        add_input = np.c_[np.zeros(len(x), dtype=int), extra_input][indices, chosen]
        picked = outcomes[indices, chosen]
        for seed in SEEDS:
            use = seeds[indices] == seed
            ind = indices[use]
            n = len(ind)
            total_gen = primary_gen[ind] + paid[use]
            summary = dict(n=n, correct=int(picked[use].sum()), original_correct=int(baseline[ind,0].sum()),
                           accuracy_delta_pp=float(100 * (picked[use]-baseline[ind,0]).mean()),
                           generated_saving_pct=float(100*(1-total_gen.sum()/baseline[ind,1].sum())),
                           generated_per_question=float(total_gen.mean()),
                           extra_submitted_per_question=float(add_input[use].mean()),
                           choices=np.bincount(chosen[use],minlength=3).tolist())
            if expected is not None:
                summary["extra_generation_wape_pct"] = (
                    float(100*np.abs(expected[use]-paid[use]).sum()/paid[use].sum()) if paid[use].sum() else None
                )
            report[seed] = summary
        return report

    for fold in range(5):
        training, test = ids[batch_folds != fold], ids[batch_folds == fold]
        fitted = {}
        for penalty in PENALTIES:
            train_pred = np.empty((len(training),4))
            for g in sorted(set(batch_folds[training])):
                hold = batch_folds[training] == g
                fit_indices = training[~hold]
                train_pred[hold] = fit_ridge(x[fit_indices], x[training[hold]], target[fit_indices], penalty)
            fitted[penalty] = (train_pred,fit_ridge(x[training],x[test],target[training],penalty))
        picks[fold] = {}
        for mode, result in (("both",current_final),("restart_only",control_final)):
            candidates=[]
            for penalty, (fit, _) in fitted.items():
                for price in PRICES:
                    verdict=tally(select(fit,training,price,mode),training)
                    saving=min(val["generated_saving_pct"] for val in verdict.values())
                    if saving>=50:
                        candidates.append((min(val["accuracy_delta_pp"] for val in verdict.values()),saving,penalty,price))
            _,_,penalty,price=max(candidates,key=lambda value:value[:2])
            picks[fold][mode]=dict(penalty=penalty,price=price)
            _, pred=fitted[penalty]
            result[test]=select(pred,test,price,mode)
            if mode=="both":
                price_predictions[test]=np.c_[np.zeros(len(test)),np.maximum(0.,pred[:,2:])][np.arange(len(test)),result[test]]
    return dict(
        nested=tally(current_final,ids,price_predictions),
        restart_only=tally(control_final,ids),
        incumbent=tally(np.zeros(len(x),dtype=int),ids),
        always_verify_when_available=tally(np.where(available[:,0],1,0),ids),
        always_restart=tally(np.full(len(x),2,dtype=int),ids),
        selected_by_fold=picks,
    )


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, read
    from voc_controller.state import State

    reference = root / "mmlupro-477-route-confirmation"
    source = root / "mmlupro-477-full-batch-development"
    src, ref = (read(p / "AUDIT.json") for p in (source, reference))
    lock = portable_voc.hash_file(REG)
    plan = portable_voc.verify_inputs(REG, lock)
    backend, router, bank = v60.gate.backend_for(REG, plan)
    assert router.sha256 == portable_voc.Q_SHA
    scorer = load_score_module(Path(plan["scorer_path"]))
    metadata = {r["id"]:r for r in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    out = root / "mmlupro-bounded-correction-development"
    (out/"batches").mkdir(parents=True,exist_ok=True)
    manifest = out/"manifest.json"
    frozen = dict(registration=lock, budget=CAP, arms=list(ARMS),
                  runner=portable_voc.hash_file(Path(__file__)),
                  frozen_q_sha256=router.sha256, model_sha256=portable_voc.MODEL_SHA,
                  source=portable_voc.hash_file(source/"AUDIT.json"),
                  reference=portable_voc.hash_file(reference/"AUDIT.json"))
    if manifest.exists():
        assert read(manifest)["registration"] == frozen
    status = dict(registration=frozen, states=0, target=954, status="running", errors=0, started=utc())
    atomic(manifest,status)
    ledger = {}; vectors=[]; folds=[]; seeds=[]; labels=[]; extras=[]; submitted=[]
    feasible=[]; primary_hit=[]; primary_gen=[]; baseline=[]
    try:
        for name,digest in sorted(src["batch_hashes"].items()):
            a,b=reference/"batches"/name,source/"batches"/name
            assert portable_voc.hash_file(a)==ref["verified_batches"][name]
            assert portable_voc.hash_file(b)==digest
            control, old=read(a),read(b)
            ids,seed=old["ids"],old["seed"]
            assert (control["ids"],control["seed"])==(ids,seed)
            path=out/"batches"/name
            if not path.exists():
                order=list(ARMS)
                random.Random(name+"bounded-correction-v1").shuffle(order)
                arms={a:correction(backend,v60.short,scorer,[bank[i] for i in ids],old["rows"],a,seed) for a in order}
                atomic(path,dict(ids=ids,seed=seed,arms=arms,order=order))
            ledger[name]=portable_voc.hash_file(path)
            result=read(path)
            assert (result["ids"],result["seed"])==(ids,seed)
            fold=sha256(("bounded-correction-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
            for i,(qid,row,origin) in enumerate(zip(ids,old["rows"],control["arms"]["original70"]["rows"],strict=True)):
                assert (qid,seed)==(row["id"],row["seed"])==(origin["problem_id"],origin["seed"])
                opts=options(bank[qid].question)
                from voc_baseline.grading import numeric_value
                readout=row.get("late_readout") or {}
                vectors.append(np.r_[features(metadata[qid]),prefix_features(row,[float(numeric_value(v)) for v in opts]),
                    q_features(router,State.from_dict(row["state"])),bool(readout),readout.get("margin",0.)])
                alternatives=[result["arms"][a][0][i] for a in ARMS]
                for v in alternatives:
                    if v is not None:
                        assert v["correct"]==v60.short.score(bank[qid],r"\boxed{"+v["choice"]+"}")
                folds.append(fold); seeds.append(seed); primary_gen.append(row["output_tokens"])
                primary_hit.append(int(row["correct"]))
                baseline.append([int(origin["correct"]),origin["output_tokens"]])
                feasible.append([v is not None for v in alternatives])
                labels.append([v["correct"] if v else int(row["correct"]) for v in alternatives])
                extras.append([v["generated"] if v else 0 for v in alternatives])
                submitted.append([v["submitted"] if v else 0 for v in alternatives])
            status.update(states=len(labels),updated=utc())
            atomic(manifest,status)
            print(json.dumps({"states":status["states"],"target":954}),flush=True)
        assert len(labels)==954
        audit=evaluate(*(np.array(values) for values in (vectors,folds,seeds,labels,extras,submitted,
                                                         feasible,primary_hit,primary_gen,baseline)))
        audit.update(registration=frozen, batches=ledger, finished=utc(),
                     scope="Physical terminal actions on already measured development outputs. Grouped nested "
                           "cross-fit combines those traces for generated-token and accuracy accounting. "
                           "The whole policy with split adaptive batches and its wall time require online verification.")
        atomic(out/"AUDIT.json",audit)
        status["status"]="complete"
        print(json.dumps({k:v for k,v in audit.items() if k!="batches"},indent=2))
    except BaseException as error:
        status.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        status["updated"]=utc()
        atomic(manifest,status)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
