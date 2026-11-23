"""Test numerical reasoning before showing the unchanged author choices."""

from dataclasses import replace
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, options
import portable_voc


REFERENCES_CHOICES = re.compile(
    r"\b(?:which of the following|which of these|among (?:the following|these)|"
    r"(?:from|among) the (?:choices|options)|(?:following|listed) (?:options|choices))\b",
    re.I,
)


def defer(problem):
    stem = problem.question.rsplit(" Answer choices are ",1)[0]
    if REFERENCES_CHOICES.search(stem):
        return problem
    return replace(problem,question=stem+" Give the numerical value.")


def selected_output(backend, short, original, working, rows, states, scorer):
    from voc_baseline.grading import extract_answer, numeric_value

    pending, queue = [], []
    submitted, outputs = 0,0
    for i,(row,state,(old,_),(new,_)) in enumerate(zip(rows,states,original,working,strict=True)):
        choices = options(old.question)
        available = {numeric_value(x) for x in choices}
        try:
            valid = numeric_value(extract_answer(row["accepted"]) or "") in available
        except ValueError:
            valid = False
        answer = row["answer"]
        if not answer or (valid and row["route"]!="repair"):
            continue
        history = answer["token_ids"][:-1] if answer["finish_reason"]=="eos" else answer["token_ids"]
        suffix = "\n\n"
        if old.question!=new.question:
            suffix += "Answer choices are "+", ".join(choices)+". "
        suffix += "Choose the listed numerical value most supported by the work above. Final answer: "+r"\boxed{"
        context = short.complete_state_input(backend,state)+history+backend.encode(suffix)
        cases = [backend.encode(x+"}") for x in choices]
        queue.append((context,cases,choices,0))
        pending.append(i)
    for i,(text,margin,credit),(ctx,tokens,_,_) in zip(pending,scorer(backend,queue),queue,strict=True):
        row = rows[i]
        inp = len(ctx)+len(tokens)*(max(map(len,tokens))-1)
        row["readout"] = dict(value=text,margin=margin,submitted=inp,output_charge=credit)
        row["accepted"] = r"\boxed{"+text+"}"
        row["correct"] = short.score(original[i][0],row["accepted"])
        row["ledger"]["readout_selected_output_charge"] = credit
        row["output_tokens"] += credit
        submitted += inp
        outputs += credit
    return submitted,outputs


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    original=root/"mmlupro-477-route-confirmation"
    current=root/"mmlupro-477-full-batch-development"
    previous=root/"mmlupro-budget-split-development"
    out=root/"mmlupro-deferred-options-development"
    out.mkdir(exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    manifest=out/"manifest.json"
    outcome={a:read(a/"AUDIT.json") for a in (original,current,previous)}
    lock=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,lock)
    groups=sorted(outcome[previous]["batches"])
    frozen={
        "registration":lock, "code_sha256":portable_voc.hash_file(Path(__file__)),
        "old_audits_sha256":{a.name:portable_voc.hash_file(a/"AUDIT.json") for a in outcome},
        "groups":groups, "target":256,"scoring_phase":plan["phase"],
        "design":"Use existing v60 native and answer budgets. For a self-contained numerical stem, hide answer choices in the early reasoning and answer phase, then provide precisely the same choices in their original order for any numeric readout. Do not defer choices from a stem that refers to them.",
        "scope":"Label-independent subsample of the already tested 477 MMLU-Pro questions. Each group uses the same questions, seed and batch size as the paid controls. Model timings are measured in distinct windows.",
    }
    if manifest.exists():
        assert read(manifest)["protocol"]==frozen
    stats={"protocol":frozen,"status":"running","states":0,"errors":0,"started":utc()}
    atomic(manifest,stats)
    model,router,bank=v60.gate.backend_for(REG,plan)
    scorer=load_score_module(Path(plan["scorer_path"]))
    final=[]
    hashes={}
    try:
        for name in groups:
            old=original/"batches"/name
            new=current/"batches"/name
            assert portable_voc.hash_file(old)==outcome[original]["verified_batches"][name]
            assert portable_voc.hash_file(new)==outcome[current]["batch_hashes"][name]
            base,short=read(old),read(new)
            ids,seed=base["ids"],base["seed"]
            assert (short["ids"],short["seed"])==(ids,seed) and len(ids)==8
            batch=[(bank[q],seed) for q in ids]
            revised=[(defer(p),s) for p,s in batch]
            result=out/"batches"/name
            if not result.exists():
                meter=RequestLedger(model)
                start=perf_counter()
                states=v60.checkpoint(meter,revised,64)
                answers=v60.decode(meter,revised,states,0.,v60.FIRST_CAP,plan["phase"])
                rows=v60.candidate(meter,router,revised,states,answers,plan["locked_v60_arm"])
                extra_in,extra_out=selected_output(model,v60.short,batch,revised,rows,states,scorer)
                elapsed=perf_counter()-start
                for row,(a,_),(b,_) in zip(rows,batch,revised,strict=True):
                    row["deferred"]=a.question!=b.question
                assert meter.generated+extra_out==sum(r["output_tokens"] for r in rows)
                atomic(result,dict(ids=ids,seed=seed,rows=rows,generated=meter.generated+extra_out,
                                   submitted=meter.submitted+extra_in,wall=elapsed))
            b=read(result)
            assert (b["ids"],b["seed"])==(ids,seed)
            hashes[name]=portable_voc.hash_file(result)
            for q,a,c,d in zip(ids,base["arms"]["original70"]["rows"],short["rows"],b["rows"],strict=True):
                assert all((r["problem_id"],r["seed"])==(q,seed) for r in (a,c,d))
                assert d["correct"]==v60.short.score(bank[q],d["accepted"])
                assert sum(d["ledger"].values())==d["output_tokens"]
            comparisons=[]
            for case in (base["arms"]["original70"],short,b):
                comparisons.append([sum(r["correct"] for r in case["rows"]),
                                    case["generated"],case["submitted"],case["wall"]])
            final.append((name,seed,np.array(comparisons),sum(r["deferred"] for r in b["rows"])))
            stats["states"]+=len(ids)
            atomic(manifest,stats)
            print(json.dumps({"states":stats["states"],"target":256}),flush=True)
        assert stats["states"]==256
        stats["status"]="complete"
    except BaseException as error:
        stats.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        stats["updated"]=utc()
        atomic(manifest,stats)
    effects={}
    for seed in SEEDS:
        sets=[arm for _,s,arm,_ in final if s==seed]
        joined=np.stack(sets)
        a,b,c=joined.sum(axis=0)
        samples=np.random.default_rng(103417).integers(len(sets),size=(10000,len(sets)))
        differences=(joined[samples,2,0]-joined[samples,1,0]).sum(axis=1)*100/128
        effects[seed]=dict(n=128,original_correct=int(a[0]),existing_correct=int(b[0]),deferred_correct=int(c[0]),
                           differences_pp_vs_v60=100*(c[0]-b[0])/128,
                           paired_ci95_pp_vs_v60=np.quantile(differences,[.025,.975]).tolist(),
                           differences_pp_vs_original70=100*(c[0]-a[0])/128,
                           generated_saving_pct_vs_original70=100*(1-c[1]/a[1]),
                           total_saving_pct_vs_original70=100*(1-(c[1]+c[2])/(a[1]+a[2])),
                           total_saving_pct_vs_v60=100*(1-(c[1]+c[2])/(b[1]+b[2])),
                           deferred_questions=sum(n for _,s,_,n in final if s==seed))
    atomic(out/"AUDIT.json",dict(by_seed=effects,batches=hashes,scope=frozen["scope"]))
    print(json.dumps(effects,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

