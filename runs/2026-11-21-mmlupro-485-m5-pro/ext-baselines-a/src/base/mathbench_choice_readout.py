"""Compare two late, choice-constrained readouts on physically generated v60 traces."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

from mathbench_v60_confirmation import REG, SEEDS
import portable_voc


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def load_score_module(path):
    spec = spec_from_file_location("existing_numeric_checkpoint", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score_letter_batch


def collect(source, destination):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import atomic
    from voc_baseline.grading import extract_answer, numeric_value
    from voc_controller.state import State

    checksum_reg = checksum(REG)
    plan = portable_voc.verify_inputs(REG, checksum_reg)
    backend, _, bank = v60.gate.backend_for(REG, plan)
    cohort = {r["id"]:r for r in map(json.loads, REG.with_name("cohort257.jsonl").read_text().splitlines())}
    audit = json.loads((source/"AUDIT.json").read_text())
    score = load_score_module(source.parent/"numeric_checkpoint_development.py")
    destination.mkdir(parents=True,exist_ok=True)
    batches = destination/"batches"
    batches.mkdir(exist_ok=True)
    manifest = {
        "registration": checksum_reg, "source_audit": checksum(source/"AUDIT.json"),
        "score_module": checksum(source.parent/"numeric_checkpoint_development.py"),
        "code": checksum(Path(__file__)),
        "status": "running", "errors": 0, "source_states": 514,
        "completed": 0, "physically_read_out": 0,
        "question_scope": "MathBench existing 257 published-development prompts, paired on question and seed",
        "criteria": "Only selected choice questions with an existing repair or an answer outside the offered set; compare numerical and letter readout after the actual v60 reasoning and answer-phase tokens.",
        "accounting": "Study is additive replay. New prefill and scored suffix tokens are charged as submitted inputs. The selected label or value length is charged as emitted output, and the existing full v60 generation is retained.",
    }
    path = destination/"manifest.json"
    if path.exists():
        prev = json.loads(path.read_text())
        assert all(prev[k]==manifest[k] for k in ("registration","source_audit","score_module","code"))
    atomic(path,manifest)
    try:
        for name, expected in sorted(audit["batches"].items()):
            archived = source/"batches"/name
            assert checksum(archived)==expected
            block = json.loads(archived.read_text())
            save = batches/name
            if not save.exists():
                rows, cases, pending = [], {"numeric":[], "letter":[]}, []
                for q,a,b in zip(block["ids"],block["arms"]["original70"]["rows"],
                                 block["arms"]["v60"]["rows"],strict=True):
                    problem = bank[q]
                    row = {
                        "question": q, "seed": block["seed"], "route": b["route"],
                        "original": [a["correct"],a["output_tokens"]],
                        "v60": [b["correct"],b["output_tokens"]],
                        "branch": None,
                    }
                    rows.append(row)
                    if cohort[q]["author_format"]!="scalar_choice" or not b.get("answer"):
                        continue
                    question = problem.question
                    options = question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    valid = {numeric_value(option) for option in options}
                    assert len(options)==len(valid)==4
                    try:
                        in_set = numeric_value(extract_answer(b["accepted"]) or "") in valid
                    except ValueError:
                        in_set = False
                    row["in_set"] = in_set
                    if in_set and b["route"]!="repair":
                        continue
                    row["branch"] = {}
                    pending.append(row)
                    state = State.from_dict(b["state"])
                    answer = b["answer"]
                    answer_tokens = answer["token_ids"][:-1] if answer["finish_reason"]=="eos" else answer["token_ids"]
                    context = v60.short.complete_state_input(backend,state) + answer_tokens
                    nums = backend.encode("\n\nChoose the listed numerical value most supported by the work above. Final answer: "+r"\boxed{")
                    cases["numeric"].append((context+nums,[backend.encode(o+"}") for o in options],options,0))
                    labels = "ABCD"
                    menu = ", ".join(f"{char}: {option}" for char,option in zip(labels,options,strict=True))
                    letters = backend.encode(f"\n\nOptions ({menu}). Select the option that follows from the work above. Answer letter:")
                    cases["letter"].append((context+letters,[backend.encode(" "+c) for c in labels],options,0))
                timing = {}
                for variant in cases:
                    here = perf_counter()
                    scores = score(backend, cases[variant])
                    timing[variant] = perf_counter() - here
                    for row,case,(value,margin,outputs) in zip(pending,cases[variant],scores,strict=True):
                        prompt, tokens, _, _ = case
                        row["branch"][variant] = {
                            "value":value, "margin":margin, "output_tokens":outputs,
                            "submitted":len(prompt)+len(tokens)*(max(map(len,tokens))-1),
                            "correct":v60.short.score(bank[row["question"]],r"\boxed{"+value+"}"),
                        }
                atomic(save, {"source_batch":expected, "rows":rows, "components_seconds":timing})
            checked = json.loads(save.read_text())
            assert checked["source_batch"]==expected
            manifest["completed"] += len(checked["rows"])
            manifest["physically_read_out"] += sum(row["branch"] is not None for row in checked["rows"])
            atomic(path,manifest)
            print(json.dumps({k:manifest[k] for k in ("completed","source_states","physically_read_out")}),flush=True)
        assert manifest["completed"] == manifest["source_states"]
        manifest["status"] = "complete"
    except BaseException:
        manifest.update(status="interrupted",errors=1)
        raise
    finally:
        atomic(path,manifest)
    summarize(destination)


def policy(row, name, scope, threshold):
    if not row["branch"] or (scope=="outside_options" and row["in_set"]) or (scope=="repair" and row["route"]!="repair"):
        return None
    values = row["branch"]
    if name=="agree":
        a,b=values["numeric"],values["letter"]
        return a if a["value"]==b["value"] and min(a["margin"],b["margin"])>=threshold else None
    chosen = values[name]
    return chosen if chosen["margin"]>=threshold else None


def metrics(rows, decision):
    stats = {}
    for seed in SEEDS:
        batch = [row for row in rows if row["seed"]==seed]
        baseline = sum(row["original"][0] for row in batch)
        correct = sum(row["v60"][0] for row in batch)
        original_tokens = sum(row["original"][1] for row in batch)
        extra, flips, recovered, lost = 0, 0, 0, 0
        for row in batch:
            alternate = decision(row)
            if alternate is None:
                continue
            before, after = row["v60"][0],alternate["correct"]
            flips += before!=after
            recovered += after and not before
            lost += before and not after
            correct += int(after)-int(before)
            extra += alternate["output_tokens"]
        spent = sum(row["v60"][1] for row in batch)+extra
        stats[seed] = {
            "questions":len(batch), "correct":correct, "baseline_correct":baseline,
            "accuracy_delta_pp":100*(correct-baseline)/len(batch),
            "generated_saving_pct":100*(1-spent/original_tokens),
            "correctness_flips":flips, "recovered":recovered, "lost":lost,
        }
    return stats


def summarize(destination):
    manifest = json.loads((destination/"manifest.json").read_text())
    assert manifest["status"]=="complete" and manifest["errors"]==0
    blocks = [json.loads(p.read_text()) for p in sorted((destination/"batches").glob("*.json"))]
    rows = [r for b in blocks for r in b["rows"]]
    assert len({(r["question"],r["seed"]) for r in rows})==len(rows)==514
    grid=[(kind,scope,margin) for kind in ("numeric","letter","agree")
          for scope in ("all_eligible","repair","outside_options")
          for margin in (0.,.25,.5,1.,1.5,2.,3.,4.)]
    grid.append(("numeric","all_eligible",float("inf")))
    full = {str(params):metrics(rows, lambda row: policy(row,*params)) for params in grid}
    folds = {}
    selected = {}
    for held in range(5):
        def fold(row):
            return int(sha256(row["question"].encode()).hexdigest()[:8],16)%5

        develop = [row for row in rows if fold(row)!=held]
        holdout = [row for row in rows if fold(row)==held]

        def objective(params):
            trial = metrics(develop,lambda row: policy(row,*params))
            return min(t["accuracy_delta_pp"] for t in trial.values())

        chosen = max(grid,key=objective)
        folds[held] = chosen[:2]+(chosen[2] if np.isfinite(chosen[2]) else "disabled",)
        for row in holdout:
            selected[row["question"],row["seed"]] = policy(row,*chosen)
    grouped = metrics(rows,lambda row:selected[row["question"],row["seed"]])
    payload = {
        "evaluated_questions":len(rows)//2, "readouts_each":manifest["physically_read_out"],
        "holdout_policy_by_fold":folds, "grouped_development":grouped,
        "descriptive_grid":full,
        "component_seconds":{arm:sum(b["components_seconds"][arm] for b in blocks)
                             for arm in ("numeric","letter")},
        "submitted_all_scored_inputs":{arm:sum(r["branch"][arm]["submitted"] for r in rows if r["branch"])
                                       for arm in ("numeric","letter")},
        "status":"Development only. Serial readout cost excludes any mixed-route wall-time extrapolation.",
    }
    (destination/"AUDIT.json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps({k:v for k,v in payload.items() if k!="descriptive_grid"},indent=2))


if __name__=="__main__":
    source,destination = (Path(arg) for arg in sys.argv[1:])
    collect(source,destination)

