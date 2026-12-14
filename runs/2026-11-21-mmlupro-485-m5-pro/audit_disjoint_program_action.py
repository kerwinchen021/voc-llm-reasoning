"""Test the historical MathQA arithmetic action after excluding every evaluated training item and near template."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

from tokenizers import Tokenizer
from buy_native_answer import ROOT
from collect_menu_training_returns import REL
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from reserve_fresh_numeric_panels import SOURCE
from reserve_next_author_numeric import MATHQA,MATHQA_SHA,numeric_options,pack_row
from run_resume16_transfer import panels
from stage_range_training import lines
from stage_sciq_numeric_training import stem
from stochastic_voc import mathqa_program_retrieval_development as program
from stochastic_voc import mathqa_program_retrieval_confirm as confirm
from voc_baseline.grading import grade_answer


def fresh(author,previous):
    gram=SOURCE.overlap.trigrams
    old={"prior/"+str(i):gram(stem(q)) for i,q in enumerate(previous)}
    signatures={program.source.exposure.signature(stem(q)) for q in previous}
    candidates={}
    for i in sorted(range(len(author)),key=lambda n:sha256(("source-program-check/"+str(n)).encode()).digest()):
        row=author[i];question=row["Problem"];sig=program.source.exposure.signature(question)
        opts=numeric_options(row["options"])
        if not opts or sig in signatures:continue
        ans=row["correct"].strip().lower()
        if ans not in opts:continue
        labels,vals=zip(*opts.values(),strict=True)
        result=pack_row(f"mathqa:train:{i}",question,labels,vals,list(opts).index(ans),"math","train")
        if result is not None:
            candidates[i]=(result[0],gram(question),sig)
        if len(candidates)>=400:break
    near=SOURCE.overlap.nearest(old,{i:g for i,(_,g,_) in candidates.items()})
    selected=[];grams=[]
    for i,(row,g,sig) in candidates.items():
        if near[i][1]>=.85 or sig in signatures or any(len(g&h)/len(g|h)>=.85 for h in grams):continue
        selected.append(row);grams.append(g);signatures.add(sig)
        if len(selected)==96:break
    assert len(selected)==96
    return selected


def clean_bank(author,protected):
    gram=SOURCE.overlap.trigrams
    sig=program.source.exposure.signature
    bodies={"protected/"+str(i):gram(q) for i,q in enumerate(protected)}
    sigs={sig(q) for q in protected}
    grams={i:gram(rec["Problem"]) for i,rec in enumerate(author) if sig(rec["Problem"]) not in sigs}
    near=SOURCE.overlap.nearest(bodies,grams)
    eligible={i for i in grams if near[i][1]<.85}
    bank=[];seen=set()
    for i in sorted(eligible):
        row=author[i];question=row["Problem"];opts=numeric_options(row["options"])
        label=row["correct"].strip().lower()
        if not opts or label not in opts:continue
        code=row["linear_formula"];numbers=program.quantities(question);body=sig(question)
        if (body,code) in seen:continue
        try:value=program.execute(code,numbers)
        except (ValueError,ZeroDivisionError,OverflowError,IndexError):continue
        if value!=opts[label][1]:continue
        bank.append((i,len(numbers),body,code,program.terms(question)));seen.add((body,code))
    return bank,len(author)-len(eligible)


def run(root):
    split=root/ROOT/REL;out=split/"common-menu/program-check";out.mkdir(exist_ok=True)
    archive=split.parent/"prospective-math";manifest=read(archive/"REGISTRATION.json")
    assert hash_file(MATHQA)==MATHQA_SHA
    with ZipFile(MATHQA) as z:
        author=json.loads(z.read("train.json"))
        published=[q["Problem"] for member in ("dev.json","test.json","challenge_test.json") for q in json.loads(z.read(member))]
    previous=list(published)
    for key,h in manifest["comparison_files"].items():
        p=root/key
        if not p.exists():p=Path(key)
        assert hash_file(p)==h
        previous.extend(q["question"] for q in lines(p))
    word,_,_,_=bind(root)
    dev=lines(archive/"cohort.jsonl");dev_panel={q["id"]:"MathQA" for q in dev}
    science={}
    for panel,qs,_,_,_ in panels(root,word).values():
        for q in qs:science[q["id"]]=q;dev_panel[q["id"]]=panel
    dev+=list(science.values());assert len(dev)==80
    previous.extend(q["question"] for q in dev)
    novel=fresh(author,previous)
    new_ids={q["id"] for q in novel};assert not new_ids.intersection(dev_panel)
    # Remove exact, number-masked and near-duplicate templates before reading bank answers or formulas.
    protected=[stem(q["question"]) for q in novel+dev]
    for k in manifest["comparison_files"]:
        if "mmlu-blind-fusion-holdout-protocol/" in k:protected.extend(stem(q["question"]) for q in lines(root/k))
    assert len(protected)==96+80+105
    registration=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),archive=MATHQA_SHA,
        historical_code=hash_file(Path(program.__file__)),historical_rule=hash_file(Path(confirm.__file__)),
        comparisons=hash_file(archive/"REGISTRATION.json"),fresh=[q["id"] for q in novel],
        minimum_similarity=confirm.MIN_SIMILARITY,minimum_consensus=confirm.MIN_CONSENSUS,threshold_jaccard=.85,
        scope="Training diagnostic. Draw 96 previously unused MathQA author-train questions by hash; evaluate fixed historical rule on these and 80 exposed development questions. Exclude all of these and the sealed 105 prompt-only stems from the formula bank by numeric-masked signature and token-trigram Jaccard. No formal labels or formal proposals. No per-target threshold search. Charge canonical answer tokens and tokenized question to the replacement, and report CPU costs separately."))
    tick=perf_counter();bank,excluded=clean_bank(author,protected);index=program.retrieval(bank);setup=perf_counter()-tick
    bank_fingerprint=sha256(json.dumps([(i,c) for i,_,_,c,_ in bank],separators=(",",":")).encode()).hexdigest()
    assert new_ids.isdisjoint(f"mathqa:train:{i}" for i,*_ in bank)
    tokenizer=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    outputs={};totals={}
    for q in novel+dev:
        panel=dev_panel.get(q["id"],"new-math-training");cnt=totals.setdefault(panel,Counter());cnt["n"]+=1
        tick=perf_counter()
        value,similarity,consensus,agreement=program.propose(q["question"],bank,index)
        accepted=confirm.accepted(value,similarity,consensus)
        text=r"\boxed{"+str(value)+"}" if accepted else None
        elapsed=perf_counter()-tick
        charge=len(tokenizer.encode(text,add_special_tokens=False).ids) if text else 0
        submitted=len(tokenizer.encode(q["question"],add_special_tokens=False).ids)
        result=dict(panel=panel,answer=text,similarity=similarity,consensus=consensus,agreement=agreement,
            seconds=elapsed,gen=charge,question_tokens=submitted)
        if accepted:
            result["correct"]=int(grade_answer(text,q["answer"],q["grader"]).correct)
            cnt["adopted"]+=1;cnt["correct"]+=result["correct"]
        outputs[q["id"]]=result
    atomic(out/"RESULT.json",dict(registration=registration,bank_sha256=bank_fingerprint,eligible_programs=len(bank),
        excluded_before_program_verification=excluded,index_seconds=setup,totals=totals,rows=outputs))
    print(len(bank),excluded,totals)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
