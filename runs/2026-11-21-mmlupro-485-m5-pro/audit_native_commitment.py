"""Replay causal, text-only early exits on complete Original70 calls."""
import ast
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_extension_submitted_tokens import native_input
from stochastic_voc.verify_trace_arithmetic import operands
from voc_baseline.data import Problem
from voc_controller.state import normalize_math,verification

BOX=re.compile(r"\\boxed\{\s*([-+]?[\d,.]+(?:/\d+)?)\s*\}")
NUM=re.compile(r"(?<![\w.])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
RULES=("box","ground","terminal_ground","final_answer_ground")


def events(row,question,tok):
    st=row["original_state"];raw=row["raw"]
    offered=question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
    values=list(map(Fraction,offered));stem=question.rsplit(" Answer choices are ",1)[0]
    known={Fraction(x.replace(",","")) for x in NUM.findall(stem)} | {Fraction(0),Fraction(1),Fraction(100)}
    segments=[("initial",st["reasoning"],len(st["prompt"]))]
    if raw["action"]=="STOP":base=len(st["prompt"])+len(st["reasoning"])
    else:
        cont=raw["continuation"]["token_ids"];base=len(raw["intervention_prefix_token_ids"])
        segments.append(("intervention",cont,base-len(cont)))
    segments.append(("answer",raw["answer"]["token_ids"],base+len(raw["finalization_token_ids"])))
    seen={};paid=generated=0
    for stage,ids,inputs in segments:
        paid+=inputs;line_count=0
        for end in list(range(16,len(ids),16))+[len(ids)]:
            text=tok.decode(ids[:end],skip_special_tokens=True)
            def add(rule,value,detail):
                if rule in seen or value not in values:return
                i=values.index(value)
                emit=len(tok.encode(r"\boxed{"+offered[i]+"}",add_special_tokens=False).ids)
                seen[rule]=dict(choice=i,gen=generated+end+emit,total=generated+end+emit+paid,
                                stage=stage,position=generated+end,witness=detail)
            if "box" not in seen:
                for m in BOX.finditer(text):
                    try:v=Fraction(m.group(1).replace(",",""))
                    except (ValueError,ZeroDivisionError):continue
                    add("box",v,m.group(0))
            lines=text.split("\n")
            if end<len(ids):lines=lines[:-1]
            for line in lines[line_count:]:
                if "=" not in line:continue
                evidence=verification(line)
                if not evidence or not evidence["valid"]:continue
                left=evidence["claim"].split(" = ",1)[0]
                try:
                    operation=isinstance(ast.parse(left,mode="eval").body,ast.BinOp)
                    grounded=operation and operands(left)<=known
                except (SyntaxError,ValueError,ZeroDivisionError,OverflowError):continue
                if not grounded:continue
                value=Fraction(evidence["computed_left"]);known.add(value)
                add("ground",value,evidence["claim"])
                if stage=="answer":add("final_answer_ground",value,evidence["claim"])
                if re.search(r"\b(?:therefore|answer|result|hence|thus|total)\b",line,re.I):
                    add("terminal_ground",value,evidence["claim"])
            line_count=len(lines)
        generated+=len(ids)
    assert generated==row["output_tokens"] and paid==native_input(row)
    return seen


def run(root):
    parent=study_dir(root);out=parent/"native-tail"
    reg=read(parent/"REGISTRATION.json");ids=reg["training"];seeds=reg["seeds"];src=legacy.OUTPUT/"AUDIT.json"
    seal=register(out/"COMMITMENT_REGISTRATION.json",dict(code=hash_file(Path(__file__)),source=hash_file(src),
        sample=hash_file(parent/"REGISTRATION.json"),rules=list(RULES),scope="All 256 source questions, both original seeds. Poll exact native token prefixes every 16 tokens and at native call ends. An explicit numeric box may be accepted once closed. For arithmetic inspect only complete emitted lines, require the exact checker, at least one binary operation on the left and all operands grounded in question-stem literals, 0/1/100, or earlier proven values. Return first matching offered value; charge canonical answer emission, every completed call and prompt. Fallback full Original70. No new model call, no wall inference."))
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")));bank={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    cases={str(s):{} for s in seeds}
    for name,h in read(src)["batch_hashes"].items():
        p=Path(name);assert hash_file(p)==h
        for r in read(p)["arms"]["original70"]["rows"]:
            k=r["problem_id"]
            if k not in bank:continue
            q=bank[k];ref=Problem(k,q["question"],q["answer"],q["grader"]);hit,g=legacy.regrade(r,ref)
            wins=events(r,q["question"],tok);opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
            for e in wins.values():e["correct"]=int(legacy.prior.short.score(ref,r"\boxed{"+opts[e["choice"]]+"}"))
            cases[str(r["seed"])][k]=dict(original=[hit,g,g+native_input(r)],events=wins)
    summary={}
    for s,rows in cases.items():
        assert len(rows)==len(ids);o=np.array([rows[k]["original"] for k in ids]);summary[s]={}
        for rule in RULES:
            a=o.copy();selected=0
            for i,k in enumerate(ids):
                e=rows[k]["events"].get(rule)
                if e:a[i]=[e["correct"],e["gen"],e["total"]];selected+=1
            delta=a[:,0]-o[:,0]
            summary[s][rule]=dict(selected=selected,totals=a.sum(axis=0).tolist(),wins=int((delta>0).sum()),losses=int((delta<0).sum()))
    atomic(out/"COMMITMENT.json",dict(registration=seal,source_only=True,by_seed=summary,cases=cases))
    print(summary)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
