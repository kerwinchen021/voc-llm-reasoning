"""Distinguish valid near-option calculations from wrong programs on source examples."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import freeze_abstention_budget as train
from collect_sciq_word_reviews import register
from measure_prefix_calculation import study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_program_coverage_development as expanded
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program


def round_match(value,surfaces,stem):
    values=list(map(Fraction,surfaces))
    if value in values:return values.index(value),"exact"
    ranking=sorted(range(len(values)),key=lambda i:abs(value-values[i]));i,j=ranking[:2]
    distance=abs(value-values[i]);near=abs(value-values[j])
    # Require a unique rounding cell and separation from the next offered value.
    literal=surfaces[i].strip();decimal=re.fullmatch(r"[+-]?\d+(?:\.(\d+))?",literal)
    if not decimal:return None,"off_menu"
    places=len(decimal.group(1) or "")
    if places==0 and not re.search(r"\b(approx\w*|round\w*|nearest|closest)\b",stem,re.I):return None,"off_menu"
    if 2*distance < Fraction(1,10**places) and 4*distance < near:return i,"rounded"
    return None,"off_menu"


def run(root):
    parent=study_dir(root);out=parent/"calculation";folder=out/"without-example"
    refs=[out/"AUDIT.json",folder/"AUDIT.json",parent/"REGISTRATION.json"]
    seal=register(out/"ROUNDING_REGISTRATION.json",dict(code=hash_file(Path(__file__)),files={str(p.relative_to(parent)):hash_file(p) for p in refs},
        source=train.MATHQA_SHA,scope="Diagnostic on the 256 training questions and the 64 calculation pilot; historical author formulas are a reference only. Compare exact on-menu result with a uniquely rounded decimal option, < half displayed precision, >4x farther to second option; integer rounding only if explicitly requested. Evaluate generated expressions independently, no labels used to map outputs."))
    ids=read(parent/"REGISTRATION.json")["training"];bank={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    assert hash_file(train.MATHQA)==train.MATHQA_SHA
    with ZipFile(train.MATHQA) as z:source=json.loads(z.read("dev.json"))
    def judge(k,x):
        q=bank[k];stem,menu=q["question"].rsplit(" Answer choices are ",1)
        opts=menu.removesuffix(". Give the numerical value.").split(", ");j,rule=round_match(x,opts,stem)
        return rule,None if j is None else Fraction(opts[j])==Fraction(q["answer"])
    counts=Counter()
    for k in ids:
        r=source[int(k.split(":")[-1])];nums=train.program.quantities(r["Problem"])
        try:v=expanded.evaluate(r["linear_formula"],nums)
        except (AttributeError,TypeError,ValueError,IndexError,ZeroDivisionError,OverflowError):
            counts["unsupported_or_invalid"]+=1;continue
        mode,hit=judge(k,v);counts[mode+("_correct" if hit else "_wrong" if hit is not None else "")]+=1
    reports={}
    for label,src in (("with",out),("without",folder)):
        seen={}
        for name,h in read(src/"AUDIT.json")["receipts"].items():
            p=src/name;assert hash_file(p)==h
            _,s,arm=p.stem.split("-");c=seen.setdefault(s+"_"+arm,Counter())
            for k,r in read(p)["rows"].items():
                c["n"]+=1
                if r["finish"]!="eos" and "\n" not in r["text"]:continue
                ls=r["text"].splitlines()
                code=evaluate_program("answer = "+(ls[0].strip() if ls else ""))
                if not code["valid"] or not code["operations"]:continue
                mode,hit=judge(k,Fraction(code["answer"]));c[mode+("_correct" if hit else "_wrong" if hit is not None else "")]+=1
        reports[label]=seen
    atomic(out/"ROUNDING.json",dict(registration=seal,source_reference=counts,generated=reports))
    print(counts,reports)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
