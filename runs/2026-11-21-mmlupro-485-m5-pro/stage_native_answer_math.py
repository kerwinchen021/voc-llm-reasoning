"""Freeze a small prospective five-option math development panel from an author training split."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from collect_sciq_word_reviews import register
from fit_range_original_pairs import ROOT
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_next_author_numeric import MATHQA, MATHQA_SHA, numeric_options, pack_row
from reserve_fresh_numeric_panels import SOURCE
from stage_sciq_numeric_training import stem


def run(root):
    study=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail";out=study/"prospective-math";out.mkdir(exist_ok=True)
    assert hash_file(MATHQA)==MATHQA_SHA
    with ZipFile(MATHQA) as z:author=json.loads(z.read("train.json"))
    # Only published or registered comparison rosters; the 105 protected questions use prompt-only files.
    prior=read(root/"mmlu-next-action-training/AUDIT.json")["comparison_hashes"]
    checks={root/k:h for k,h in prior.items()}
    other=[root/ROOT/p for p in ("sciq/train.jsonl","sciq/word-numbers/training.jsonl","sciq/word-numbers/development.jsonl","range-training-mixed/training.jsonl")]
    other += [root/"mmlu-author-nontest-development/cohort1151.jsonl",root/"mmlu-next-action-training/cohort.jsonl"]
    other += [p for p in Path("research/stochastic_voc").glob("*mathqa*/cohort*.jsonl")]
    checks.update({p:hash_file(p) for p in other})
    used={};known=set()
    for p,h in checks.items():
        assert hash_file(p)==h
        for row in map(json.loads,p.read_text().splitlines()):
            known.add(row["id"]);used["prior/"+str(p)+"/"+row["id"]]=SOURCE.overlap.trigrams(stem(row["question"]))
    # Compare to official nontraining stems to exclude inadvertent duplicated train members.
    with ZipFile(MATHQA) as z:
        for member in ("dev.json","test.json","challenge_test.json"):
            for i,row in enumerate(json.loads(z.read(member))):
                used[f"author/{member}/{i}"]=SOURCE.overlap.trigrams(row["Problem"])
    items={};grams={}
    for i in sorted(range(len(author)),key=lambda n:sha256(("native-answer-math-v1/"+str(n)).encode()).digest()):
        q=author[i];k=f"mathqa:train:{i}"
        if k in known:continue
        opts=numeric_options(q["options"]);ans=q["correct"].strip().lower()
        if not opts or ans not in opts:continue
        choices,vals=zip(*opts.values(),strict=True)
        row=pack_row(k,q["Problem"],choices,vals,list(opts).index(ans),"math","train")
        if row is None:continue
        item,prompt=row;g=SOURCE.overlap.trigrams(prompt)
        if not g:continue
        items[k]=item;grams[k]=g
        if len(items)>=192:break
    near=SOURCE.overlap.nearest(used,grams);cut=SOURCE.overlap.CUTOFF
    selected=[];max_internal=0.
    for k in items:
        if near[k][1]>=cut:continue
        sim=max((len(grams[k]&grams[j])/len(grams[k]|grams[j]) for j in selected),default=0.)
        if sim>=cut:continue
        selected.append(k);max_internal=max(max_internal,sim)
        if len(selected)==24:break
    assert len(selected)==24
    f=out/"cohort.jsonl";content="".join(json.dumps(items[k],ensure_ascii=False)+"\n" for k in selected)
    if f.exists():assert f.read_text()==content
    else:f.write_text(content)
    fmt=lambda p:str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
    register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),policy=hash_file(study/"PURCHASE_FROZEN.json"),
       source_sha=MATHQA_SHA,member="train.json",source_url="https://math-qa.github.io/math-QA/",size=len(author),
       comparison_files={fmt(p):h for p,h in checks.items()},compared_stems=len(used),threshold=cut,
       max_internal=max_internal,max_comparison=max(near[k][1] for k in selected),nearest={k:near[k] for k in selected},
       cohort=hash_file(f),seeds=[103303,103307],role="prospective development, not the formal SAT or ARC holdout",
       protocol="Frozen 128-token native derivation and paid option-margin purchase. Select 24 genuine five-option numeric author-training questions by prespecified hash order with near-duplicate and figure filters. No rationales or programs provided. Run complete policy and Original70 counterbalanced, same seeds and full token billing. No modification before both seeds finish."))
    print(len(selected),max(near[k][1] for k in selected),max_internal)

if __name__=="__main__":run(Path(sys.argv[1]).resolve())
