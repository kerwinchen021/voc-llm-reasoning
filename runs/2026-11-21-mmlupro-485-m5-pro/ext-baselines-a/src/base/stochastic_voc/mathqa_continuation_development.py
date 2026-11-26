"""Measure continuation and choice-aware repair on the observed MathQA truncations."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import re

from stochastic_voc import continuation_gate
from stochastic_voc import roundoff_mathqa_online as observed
from stochastic_voc import short_path as short
from stochastic_voc.budget_online import utc
from stochastic_voc.data import digest, write
from stochastic_voc.verify_gate_bridge import verify_inputs
from voc_baseline.data import load_problems
from voc_baseline.inference import derived_seed
from voc_controller.pipeline import settings
from voc_controller.state import State


ROOT = observed.DEST.with_name("stochastic-mathqa-continuation-v1-development")
PLAN = observed.REG.with_name("CAPPED_CONTINUATION_DEVELOPMENT.json")
CAPS = (64, 128, 192)
LETTER_LIMIT = 12
CHOICE = re.compile(r"(?:option\s+)?([a-e])(?:[.)])?", re.I)


def archived(plan):
    primary = json.loads((observed.DEST/"AUDIT.json").read_text())
    assert primary["states"]==800
    for path, _, _, _ in observed.paths(plan):
        assert digest(path)==primary["batch_hashes"][str(path)]
        block = json.loads(path.read_text())
        yield from zip(block["arms"]["candidate"]["rows"],block["arms"]["original70"]["rows"],strict=True)


def eligible(row):
    answer = row["answer"]
    return (row["route"]=="repair" and answer is not None and
            short.cause(answer["text"],answer["finish_reason"])=="capped_without_box")


def register():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    reg = verify_inputs(observed.REG,digest(observed.REG))
    cases=[(r["problem_id"],r["seed"]) for r, _ in archived(reg) if eligible(r)]
    assert len(cases)==360 and len(set(cases))==len(cases)
    inputs=(observed.REG,observed.DEST/"AUDIT.json",Path(__file__))
    write(PLAN,dict(created_utc=utc(),cases=cases,primary_role="Development using observed MathQA outcomes.",
         method="Extend the precise saved first answer with the same greedy decoder. Measure up to 192 new tokens. "
                "Separately ask the model to choose one of the given values by its letter after the saved answer. "
                "Selectors depend only on cap and output format. Retain the existing fallback when unresolved.",
         continuations=CAPS,letter_cap=LETTER_LIMIT,
         sha256={str(p):digest(p) for p in inputs}))
    print(json.dumps({"states":len(cases),"questions":len({q for q,_ in cases}),"caps":CAPS}))


def numeric_choices(question):
    text=question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.")
    options=text.split(", ")
    assert len(options)==5
    return dict(zip("ABCDE",options,strict=True))


def parse_letter(text):
    cleaned=text.strip()
    if cleaned.startswith(r"\boxed{") and cleaned.endswith("}"):
        cleaned=cleaned[7:-1].strip()
    match=CHOICE.fullmatch(cleaned)
    return match[1].upper() if match else None


def acquire():
    frozen=verify_inputs(PLAN,digest(PLAN))
    plan=verify_inputs(observed.REG,digest(observed.REG))
    records=[r for r, _ in archived(plan) if eligible(r)]
    assert [(r["problem_id"],r["seed"]) for r in records]==[tuple(x) for x in frozen["cases"]]
    backend,_,bank=continuation_gate.backend_for(observed.REG,plan)
    ROOT.mkdir(exist_ok=True)
    opts=replace(backend.sampling,temperature=0.)
    for offset in range(0,len(records),8):
        path=ROOT/f"batch-{offset//8:03d}.json"
        if path.exists():
            continue
        rows=records[offset:offset+8]
        prefixes=[short.complete_state_input(backend,State.from_dict(r["state"]))+r["answer"]["token_ids"] for r in rows]
        choice_maps=[numeric_choices(bank[r["problem_id"]].question) for r in rows]
        seeds=[derived_seed(r["seed"],r["problem_id"],"mathqa-continuation-v1") for r in rows]
        extension=backend.generate_to_box([(prefix,max(CAPS),s,opts) for prefix,s in zip(prefixes,seeds,strict=True)])
        choice_prompts=[]
        for prefix, choices in zip(prefixes,choice_maps,strict=True):
            table=" ".join(f"{label}={value}." for label,value in choices.items())
            instruction="\n\nChoose the most likely result from the five options. " + table + " Return only one capital option letter.\n"
            choice_prompts.append(prefix+backend.encode(instruction))
        letters=backend.generate_many([(p,LETTER_LIMIT,s,False,opts) for p,s in zip(choice_prompts,seeds,strict=True)])
        entries=[]
        for r, x, y, choices in zip(rows,extension,letters,choice_maps,strict=True):
            letter=parse_letter(y.text)
            entries.append(dict(problem_id=r["problem_id"],seed=r["seed"],extension=asdict(x),letter=asdict(y),
                                selected_scalar=choices.get(letter)))
        observed.atomic(path,dict(entries=entries,registration_sha256=digest(PLAN)))
        print(json.dumps({"extension_states":offset+len(rows),"total":len(records)}),flush=True)


def audit():
    registration=verify_inputs(PLAN,digest(PLAN))
    plan=verify_inputs(observed.REG,digest(observed.REG))
    cfg,_=settings(observed.REG.with_name("controller.json"))
    bank={p.id:p for p in load_problems(cfg.data)[0]}
    branches={}
    for path in sorted(ROOT.glob("batch-*.json")):
        block=json.loads(path.read_text())
        assert block["registration_sha256"]==digest(PLAN)
        for r in block["entries"]:
            key=(r["problem_id"],r["seed"])
            assert key not in branches
            branches[key]=r
    assert set(branches)=={tuple(v) for v in registration["cases"]}
    policies={name:dict(correct=0,tokens=0,changed=0,gained=0,lost=0)
              for name in ("original70","base","choice",*(f"continue{n}" for n in CAPS),"continue128+choice")}
    for r, original in archived(plan):
        q=r["problem_id"]
        key=(q,r["seed"])
        old=r["correct"]
        replay={"original70":(original["correct"],original["output_tokens"],False),
                **{name:(old,r["output_tokens"],False) for name in policies if name!="original70"}}
        if key in branches:
            a=branches[key]
            committed=r["ledger"]["prefix"]+r["ledger"]["answer"]
            n=len(a["extension"]["token_ids"])
            box=short.complete_box(a["extension"]["text"])
            for cap in CAPS:
                if box and n<=cap:
                    replay[f"continue{cap}"]=(short.score(bank[q],box),committed+n,True)
                else:
                    replay[f"continue{cap}"]=(old,r["output_tokens"]+min(n,cap),False)
            scalar=a["selected_scalar"]
            letter_tokens=len(a["letter"]["token_ids"])
            choice=r"\boxed{"+scalar+"}" if scalar else None
            if choice:
                replay["choice"]=(short.score(bank[q],choice),committed+letter_tokens,True)
            else:
                replay["choice"]=(old,r["output_tokens"]+letter_tokens,False)
            intermediate=replay["continue128"]
            replay["continue128+choice"]=intermediate if intermediate[2] else (
                replay["choice"][0],replay["choice"][1]+min(n,128),replay["choice"][2])
        for name,(hit,cost,altered) in replay.items():
            d=policies[name]
            d["correct"]+=hit
            d["tokens"]+=cost
            d["changed"]+=altered
            d["gained"]+=hit and not old
            d["lost"]+=old and not hit
    original=policies["original70"]
    out=dict(states=800,questions=400,primary_scope="Measured branches on development traces. Policy totals add actual "
             "generated tokens for every chosen branch. Serving latency and fresh questions require a separate run.",
             eligible_states=len(branches),correct_target=original["correct"]+1,token_target=original["tokens"]//2,
             policies=policies,registration_sha256=digest(PLAN))
    observed.atomic(ROOT/"AUDIT.json",out)
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("register","run","audit"))
    {"register":register,"run":acquire,"audit":audit}[parser.parse_args().mode]()
