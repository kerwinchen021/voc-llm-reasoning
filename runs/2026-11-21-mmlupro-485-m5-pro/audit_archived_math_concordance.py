"""Counterfactual prefix stops in the exposed 896-question legacy MathQA study."""
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from transformers import AutoTokenizer
import freeze_abstention_budget as train
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file, MODEL
from stochastic_voc import mathqa_extension_submitted_tokens as submitted
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.data import Problem

NUMBER = re.compile(r"(?<![\w.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?![\w]|[.]\d)")
CONCLUSION = re.compile(r"(?:=\s*|(?:answer|result|total)\s+(?:is|of)\s+)[\s$*]*$", re.I)
RULES = ("legacy", "original", "retain_trusted", "agree_any", "agree_derived", "agree_conclusion")


def numeric(text):
    hits = []
    for m in NUMBER.finditer(text):
        try:
            parts=m.group().replace(",","").split("/")
            val=Fraction(parts[0]) / (Fraction(parts[1]) if len(parts)>1 else 1)
            hits.append((val,m.start()))
        except ZeroDivisionError:
            pass
    return hits


def run(root):
    study = root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32"
    out = study/"archive896"
    out.mkdir(exist_ok=True)
    src = legacy.OUTPUT/"AUDIT.json"
    roster = legacy.ROOT/"cohort896.jsonl"
    frozen = read(study/"FROZEN.json")
    data = {q["id"]:q for q in map(json.loads,roster.read_text().splitlines())}
    seed_ids = list(legacy.SEEDS)
    assert len(data)==896 and hash_file(train.MATHQA)==frozen["source_hash"]
    seal = register(out/"REGISTRATION.json", dict(code=hash_file(Path(__file__)), source=hash_file(src),
        roster=hash_file(roster), frozen=hash_file(study/"FROZEN.json"), seeds=seed_ids,
        scope="Retrospective measured-prefix replay on previously exposed 896 author validation questions with legacy seeds. Start from legacy 640 cascade, optionally replace historically weak projected/two_projected decisions by full Original70. For model fallbacks, at end of native initial prefix, compare an optional arithmetic proposal (even below old acceptance threshold) to numeric evidence in generated text. Trusted symbolic routes existing/expanded stay untouched. Fixed evidence rules: any mention, mention absent from numerical question stem, explicit result or equality. These three are diagnostic comparisons. Regrade all 3584 starting outputs from their receipts. Never use fresh 32 answers. Report physical native inputs plus generated, conservative upper/lower restart suffix accounting and CPU equivalents on symbolic answers. No latency claims."))
    with ZipFile(train.MATHQA) as z:
        author=json.loads(z.read("train.json"))
    gram=train.SOURCE.overlap.trigrams
    stems=[train.stem(q["question"]) for q in data.values()]
    blocked={train.program.source.exposure.signature(s) for s in stems}
    ids=[i for i in frozen["program_bank_ids"] if train.program.source.exposure.signature(author[i]["Problem"]) not in blocked]
    near=train.SOURCE.overlap.nearest({j:gram(s) for j,s in enumerate(stems)}, {i:gram(author[i]["Problem"]) for i in ids})
    ids=[i for i in ids if near[i][1]<.85]
    bank,index=train.bank_index(author,ids)
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL.parent),local_files_only=True)
    def tokens(s):
        return len(tokenizer.encode(s,add_special_tokens=False))
    cache={}
    for k,q in data.items():
        text=q["question"]
        val,*_=train.program.propose(text,bank,index)
        cache[k]=(val,{v for v,_ in numeric(train.stem(text))},tokens(text))
    used=set()
    differing=Counter()
    book={str(s):{rule:np.zeros(4,dtype=int) for rule in RULES} for s in seed_ids}
    physical={str(s):defaultdict(int) for s in seed_ids}
    switches={str(s):{rule:Counter() for rule in RULES[3:]} for s in seed_ids}
    base=read(src)
    for name,h in base["batch_hashes"].items():
        path=Path(name)
        assert hash_file(path)==h
        raw=read(path); seed=raw["seed"]; s=str(seed)
        for k,o,c in zip(raw["ids"],raw["arms"]["original70"]["rows"],raw["arms"]["candidate"]["rows"],strict=True):
            q=data[k]; p=Problem(k,q["question"],q["answer"],q["grader"])
            assert k==o["problem_id"]==c["problem_id"] and seed==o["seed"]==c["seed"] and (k,seed) not in used
            used.add((k,seed))
            val,given,query=cache[k]
            def bill(r):
                hit,gen=legacy.regrade(r,p)
                physical[s]["original" if r is o else "legacy"]+=gen
                lo,hi=submitted.inputs(r,p.question,tokenizer)
                if r["route"] in legacy.PROGRAMS:
                    gen+=tokens(r"\boxed{"+str(r["prediction"])+"}"); lo+=query; hi+=query
                return np.array([hit,gen,lo+gen,hi+gen],dtype=int)
            reference,old=bill(o),bill(c)
            book[s]["original"]+=reference;book[s]["legacy"]+=old
            replaced=c["route"] in ("projected","two_projected")
            fallback=o if replaced else c
            start=reference if replaced else old
            book[s]["retain_trusted"]+=start
            tests=[False]*3
            if fallback["route"] not in legacy.PROGRAMS and val is not None:
                state=fallback["original_state"]
                differing[s]+=int(state["reasoning"]!=o["original_state"]["reasoning"])
                text=tokenizer.decode(state["reasoning"],skip_special_tokens=True)
                positions=[i for v,i in numeric(text) if v==val]
                tests=[bool(positions),bool(positions) and val not in given,any(CONCLUSION.search(text[max(0,i-45):i]) for i in positions)]
                if any(tests):
                    output=r"\boxed{"+str(val)+"}"
                    gen=len(state["reasoning"])+tokens(output);total=gen+len(state["prompt"])+query
                    alternative=np.array([int(legacy.prior.short.score(p,output)),gen,total,total])
            for rule,transfer in zip(RULES[3:],tests,strict=True):
                book[s][rule]+=alternative if transfer else start
                if transfer:
                    switches[s][rule].update(n=1,wins=int(alternative[0]>start[0]),losses=int(alternative[0]<start[0]))
    assert len(used)==1792
    for arm,field in (("original","original_tokens"),("legacy","candidate_tokens")):
        assert np.isclose(sum(v[arm] for v in physical.values())/len(used),base[field])
    results={s:{k:v.tolist() for k,v in rules.items()} for s,rules in book.items()}
    atomic(out/"AUDIT.json",dict(registration=seal,bank_size=len(ids),questions=896,states=1792,raw_regraded=3584,
         totals=results,switches=switches,proposal_states_with_different_original_prefix=differing,generated_physical_legacy=physical,
         fields=["hits","generated_including_cpu_equivalents","total_lower","total_upper"],independent=False))
    print(results,switches)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
