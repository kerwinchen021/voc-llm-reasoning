"""Score numerical choices directly from the recorded 384-token draft."""

import argparse
from collections import Counter, defaultdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from mathbench_choice_readout import load_score_module
from mmlupro_cap512_continuation import READOUT_MARGIN
from mmlupro_cap512_raw_readout import CUE, NAME as RAW512, measure
from mmlupro_initial_cap_checkpoint import checkpoint, controls, reconcile
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read, recover
import portable_voc
from voc_baseline.grading import grade_answer


NAME = "mmlupro-cap384-raw-readout"


def request_budget(row, problem, tokenizer):
    answer, state = row["answer"], row["state"]
    assert answer["finish_reason"]=="length"
    base_in = recover({"state":state,"answer":answer},tokenizer)
    base_out = len(state["reasoning"])+len(answer["token_ids"])
    encode = tokenizer.encode
    widths = {value:len(encode(value+"}",add_special_tokens=False).ids)
              for value in options(problem["question"])}
    assert len(widths)>=2 and min(widths.values())>0
    submission = (base_in-len(state["prompt"])+len(answer["token_ids"])
                  +len(encode(CUE,add_special_tokens=False).ids)+len(widths)*(max(widths.values())-1))
    return base_in,base_out,submission,widths


def check_receipt(receipt, budget, problem):
    base_in,base_out,submission,widths = budget
    value = receipt["value"]
    assert value in widths and receipt["generated"]==widths[value]
    assert (receipt["base_in"],receipt["base_out"],receipt["submitted"])==(base_in,base_out,submission)
    assert receipt["correct"]==grade_answer(r"\boxed{"+value+"}",problem["answer"],problem["grader"]).correct


def tally(summary, arm, outcome, original):
    hit,generated,submitted = outcome
    summary[arm].update(n=1,correct=hit,generated=generated,submitted=submitted,
                       corrected=int(hit>original[0]),spoiled=int(hit<original[0]))


def collect(root, study, preflight):
    portable_voc.bridge()
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic

    sources,questions,seeds,batches = controls(root,study)
    tokenizer_path = portable_voc.MODEL.with_name("tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    output = root/f"{NAME}-{study}-development"
    output.mkdir(exist_ok=True)
    read512 = root/RAW512
    existing = read(read512/"ACQUISITION.json") if preflight and study=="477" else None
    tokenizer_hash = portable_voc.hash_file(tokenizer_path)
    progress = Counter()
    if preflight:
        budgets = defaultdict(Counter)
        for name,ids,seed,short,long,_ in batches:
            summary = budgets[seed]
            if existing:
                path = read512/"batches"/name
                assert portable_voc.hash_file(path)==existing["batches"][name]
                old = read(path)
                assert (old["ids"],old["seed"])==(ids,seed)
                for key,row,receipt in zip(ids,long["rows"],old["rows"],strict=True):
                    assert (receipt is not None)==((row["answer"] or {}).get("finish_reason")=="length")
                    if receipt is not None:
                        check_receipt(receipt,request_budget(row,questions[key],tokenizer),questions[key])
                        summary["verified_existing_512_receipts"] += 1
            for key,a,b in zip(ids,short["rows"],long["rows"],strict=True):
                summary["states"] += 1
                if checkpoint(a,b):
                    _,_,inputs,widths = request_budget(a,questions[key],tokenizer)
                    summary.update(readout_requests=1,expected_readout_submitted=inputs,
                                   readout_generated_lower_bound=min(widths.values()),
                                   readout_generated_upper_bound=max(widths.values()))
        assert all(budgets[s]["states"]==len(questions) for s in seeds)
        if existing:
            assert sum(b["verified_existing_512_receipts"] for b in budgets.values())==151
            sources[str((read512/"ACQUISITION.json").relative_to(root))] = portable_voc.hash_file(
                read512/"ACQUISITION.json")
        atomic(output/"PREFLIGHT.json",dict(study=study,sources=sources,by_seed=budgets,model_run=False,
            runner_sha256=portable_voc.hash_file(Path(__file__)),tokenizer_sha256=tokenizer_hash,
            scope="CPU only. Checks the existing draft and the cost formula. Generated bounds cover the "
            "score-selected option token lengths; they are not model results."))
        print(json.dumps(budgets,indent=2),flush=True)
        return

    from stochastic_voc import evidence_restart as v60

    registration = REG if study=="477" else portable_voc.CROSS
    registration_hash = portable_voc.hash_file(registration)
    plan = portable_voc.verify_inputs(registration,registration_hash)
    development = portable_voc.verify_inputs(REG,portable_voc.hash_file(REG))
    scorer_path = portable_voc.source_path(development["scorer_path"])
    assert set(plan["ids"])==set(questions) and tuple(plan["seeds"])==seeds
    protocol = dict(study=study,registration=registration_hash,model=portable_voc.MODEL_SHA,q=portable_voc.Q_SHA,
        tokenizer=tokenizer_hash,scorer=portable_voc.hash_file(scorer_path),sources=sources,
        runner=portable_voc.hash_file(Path(__file__)),readout_runner=portable_voc.hash_file(
            Path(measure.__code__.co_filename)))
    manifest = output/"manifest.json"
    (output/"batches").mkdir(exist_ok=True)
    with (output/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior = read(manifest) if manifest.exists() else dict(registration=protocol,started=utc())
        assert json.dumps(prior["registration"],sort_keys=True)==json.dumps(protocol,sort_keys=True)
        if prior.get("status")=="complete":
            receipt = read(output/"AUDIT.json")
            assert receipt["registration"]==prior["registration"]
            assert all(portable_voc.hash_file(output/"batches"/p)==h for p,h in receipt["batches"].items())
            return
        lifecycle = dict(registration=protocol,started=prior["started"],status="running",
                         states=0,target=len(questions)*len(seeds),readouts=0,errors=0)
        atomic(manifest,lifecycle)
        try:
            backend,q,bank = v60.gate.backend_for(registration,plan)
            assert q.sha256==portable_voc.Q_SHA and set(bank)==set(questions)
            scorer = load_score_module(scorer_path)
            hashes,total,seconds = {},defaultdict(lambda:defaultdict(Counter)),Counter()
            seen = set()
            for name,ids,seed,short,long,old in batches:
                path = output/"batches"/name
                anchor = sha256(json.dumps(short,sort_keys=True).encode()).hexdigest()
                short_cost,long_cost = (reconcile(arm,tokenizer) for arm in (short,long))
                if not path.exists():
                    rows,elapsed = measure(backend,v60,scorer,bank,short["rows"])
                    atomic(path,dict(ids=ids,seed=seed,source=anchor,rows=rows,readout_seconds=elapsed))
                saved = read(path)
                assert (saved["ids"],saved["seed"],saved["source"])==(ids,seed,anchor)
                for key,a,b,r,o,low,high in zip(ids,short["rows"],long["rows"],saved["rows"],old["rows"],
                                                short_cost,long_cost,strict=True):
                    pair = (key,seed)
                    assert pair not in seen and pair==(a["id"],a["seed"])==(b["id"],b["seed"])==(o["problem_id"],o["seed"])
                    seen.add(pair)
                    assert (r is not None)==checkpoint(a,b)
                    original = (o["correct"],o["output_tokens"],o["input_tokens_submitted"])
                    direct = guarded = low
                    if r is not None:
                        check_receipt(r,request_budget(a,questions[key],tokenizer),questions[key])
                        direct = (r["correct"],r["base_out"]+r["generated"],r["base_in"]+r["submitted"])
                        guarded = direct if r["margin"]>=READOUT_MARGIN else (
                            low[0],low[1]+r["generated"],low[2]+r["submitted"])
                        progress["readouts"] += 1
                    for arm,outcome in (("original70",original),("fixed_384",low),("fixed_512",high),
                                        ("raw_384",direct),("raw_384_guarded",guarded)):
                        tally(total[seed],arm,outcome,original)
                seconds[seed] += saved["readout_seconds"]
                hashes[name] = portable_voc.hash_file(path)
                lifecycle.update(states=len(seen),readouts=progress["readouts"],updated=utc())
                atomic(manifest,lifecycle)
            assert seen=={(key,seed) for key in questions for seed in seeds}
            atomic(output/"AUDIT.json",dict(registration=protocol,batches=hashes,by_seed=total,
                readout_component_seconds=seconds,finished=utc(),
                scope="Physically scored 384-token drafts on exposed development data. The two raw "
                "controls combine the previously measured prefix with this readout. A rejected guarded "
                "readout includes both its cost and measured fixed-384 recovery. This experiment "
                "measures the readout component, with no paired end-to-end timing."))
            lifecycle["status"]="complete"
        except BaseException as exc:
            lifecycle.update(status="interrupted",errors=1,detail=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            lifecycle["updated"]=utc()
            atomic(manifest,lifecycle)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("study",choices=("477","485"))
    parser.add_argument("--preflight",action="store_true")
    args = parser.parse_args()
    collect(args.root,args.study,args.preflight)
