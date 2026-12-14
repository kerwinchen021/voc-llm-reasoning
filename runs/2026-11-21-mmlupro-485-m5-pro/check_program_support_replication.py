"""Prospective source replication of one versus multiple distinct training-template votes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from scipy.stats import binomtest
from audit_disjoint_program_action import clean_bank
from buy_native_answer import ROOT
from collect_menu_training_returns import REL
from collect_program_strata_returns import roster
from collect_sciq_word_reviews import register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import SOURCE
from reserve_next_author_numeric import MATHQA,MATHQA_SHA,numeric_options,pack_row
from stage_range_training import lines
from stage_sciq_numeric_training import stem
from stochastic_voc import mathqa_program_retrieval_development as program
from stochastic_voc import mathqa_program_retrieval_confirm as confirm
from voc_baseline.grading import grade_answer


def plan(author,previous):
    sig=program.source.exposure.signature;gram=SOURCE.overlap.trigrams
    signatures={sig(stem(q)) for q in previous}
    protected={str(i):gram(stem(q)) for i,q in enumerate(previous)}
    cand={}
    for i in sorted(range(len(author)),key=lambda n:sha256(("program-multiple-votes-384/"+str(n)).encode()).digest()):
        r=author[i];question=r["Problem"];sign=sig(question)
        if sign in signatures:continue
        opts=numeric_options(r["options"]);label=r["correct"].strip().lower()
        if not opts or label not in opts:continue
        labels,vs=zip(*opts.values(),strict=True)
        z=pack_row(f"mathqa:train:{i}",question,labels,vs,list(opts).index(label),"math","train")
        if z:cand[i]=(z[0],gram(z[1]),sign)
        if len(cand)==1300:break
    near=SOURCE.overlap.nearest(protected,{i:v[1] for i,v in cand.items()});kept=[];grams=[]
    for i,(q,g,sign) in cand.items():
        if near[i][1]>=.85 or sign in signatures or any(len(g&j)/len(g|j)>=.85 for j in grams):continue
        kept.append(q);grams.append(g);signatures.add(sign)
        if len(kept)==384:break
    assert len(kept)==384
    return kept


def run(root):
    split=root/ROOT/REL;src=split/"common-menu/program-check";out=src/"replication384";out.mkdir(exist_ok=True)
    assert hash_file(MATHQA)==MATHQA_SHA
    with ZipFile(MATHQA) as z:
        author=json.loads(z.read("train.json"))
        other=[r["Problem"] for f in ("dev.json","test.json","challenge_test.json") for r in json.loads(z.read(f))]
    observed,_,_,_=roster(src);old=lines(split.parent/"prospective-math/cohort.jsonl")
    previous=other+[q["question"] for q in [*observed.values(),*old]]
    meta=read(split.parent/"prospective-math/REGISTRATION.json");formal=[]
    for k,h in meta["comparison_files"].items():
        p=root/k
        if not p.exists():p=Path(k)
        assert hash_file(p)==h
        prompts=[q["question"] for q in lines(p)];previous.extend(prompts)
        if "mmlu-blind-fusion-holdout-protocol/" in k:formal.extend(prompts)
    assert len(formal)==105
    selected=plan(author,previous)
    protected=[stem(q["question"]) for q in [*selected,*observed.values(),*old]]+[stem(q) for q in formal]
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),index_builder=hash_file(Path(clean_bank.__code__.co_filename)),
        source=MATHQA_SHA,training_member="train.json",prior_ids=hash_file(src/"REGISTRATION.json"),pool=[q["id"] for q in selected],
        similarity=confirm.MIN_SIMILARITY,consensus=confirm.MIN_CONSENSUS,replication_contrast="one versus two or more distinct number-masked source templates supporting the returned answer",
        scope="Prospective 384 new author-training items drawn by fixed hash. No prior outcomes determine inclusion. Disjoint from known rosters, old 96 and formal prompt stems at numeric-masked signature and trigram Jaccard 0.85; bank exclusions apply before source program verification. Evaluate conditional accuracy and coverage only, no formal testing or end-to-end baseline. Distinct source wording need not imply distinct arithmetic programs."))
    tick=perf_counter();bank,excluded=clean_bank(author,protected);idx=program.retrieval(bank);setup=perf_counter()-tick
    assert {q["id"] for q in selected}.isdisjoint({f"mathqa:train:{i}" for i,*_ in bank})
    counts={};samples={};tick=perf_counter()
    for q in selected:
        v,sim,con,agree=program.propose(q["question"],bank,idx)
        keep=confirm.accepted(v,sim,con)
        row=dict(similarity=sim,consensus=con,agree=agree,accepted=keep)
        if keep:
            text=r"\boxed{"+str(v)+"}";hit=int(grade_answer(text,q["answer"],q["grader"]).correct)
            row.update(answer=text,correct=hit)
            for label in ("accepted","one" if agree==1 else "multiple"):
                counts.setdefault(label,Counter()).update(n=1,correct=hit)
        samples[q["id"]]=row
    assert len(samples)==384
    for r in counts.values():
        ci=binomtest(r["correct"],r["n"]).proportion_ci(method="exact")
        r["conditional_95"]=[float(ci.low),float(ci.high)]
    atomic(out/"AUDIT.json",dict(registration=seal,bank_programs=len(bank),excluded=excluded,bank_setup_seconds=setup,
        query_seconds=perf_counter()-tick,bank_hash=sha256(json.dumps([(i,c) for i,_,_,c,_ in bank],separators=(",",":")).encode()).hexdigest(),
        n=len(samples),counts=counts,rows=samples))
    print(len(bank),counts)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
