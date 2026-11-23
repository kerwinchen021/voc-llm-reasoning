"""Select training questions covering visible ARC numeric ranges without using ARC labels."""
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

import numpy as np
from collect_sciq_word_reviews import register
from fit_science_entry_q import features
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import CHOICES, SOURCE, packed, scalar_forms
from stage_sciq_numeric_training import stem

REV="2cbf8318e07b9ece895bb2ae605e71e38d623264"
HASHES={"pid_splits.json":"85c7820b9f136e572579a01dab2c77a7f8140b59211e421fa5182491d45ee3a7","problems.json":"4d9b598da966d9736dd79e430a97da861a2216aeb7483a5092350e823ab20ce7"}
FACTOR={"millimeter":".001","centimeter":".01","meter":"1","kilometer":"1000","inch":"1","foot":"12","yard":"36","mile":"63360"}
PLURAL={"feet":"foot","inches":"inch"}
ROOT="short-option-rotation-development/mmlu-transfer/science-training"
TAB_HASH="63e57d9a212740f080d4e08657d7aeda3d9f95b26c74a1bdfd9c576846d9b828"


def lines(f):
    return list(map(json.loads,f.read_text().splitlines()))


def science():
    cache=Path.home()/"Library/Application Support/VoC Runtime/source-cache"/("ScienceQA-"+REV[:8])
    cache.mkdir(exist_ok=True,parents=True)
    for name,h in HASHES.items():
        f=cache/name
        if not f.exists():
            payload=urlopen(f"https://raw.githubusercontent.com/lupantech/ScienceQA/{REV}/data/scienceqa/{name}",timeout=60).read()
            assert sha256(payload).hexdigest()==h
            f.write_bytes(payload)
        assert hash_file(f)==h
    source=read(cache/"problems.json");ids=read(cache/"pid_splits.json")["train"]
    for ix in ids:
        q=source[ix]
        if q["subject"]!="natural science" or q["image"] or len(q["choices"])!=4:continue
        if q["skill"] not in ("Choose metric units of distance, mass, and volume","Choose customary units of distance, mass, and volume"):continue
        pieces=[re.fullmatch(r"(\d+(?:\.\d+)?) (\w+)",s.strip()) for s in q["choices"]]
        if not all(pieces):continue
        units=[PLURAL.get(m[2],m[2].removesuffix("s")) for m in pieces]
        if not all(u in FACTOR for u in units):continue
        metric=[u.endswith("meter") for u in units]
        if len(set(metric))!=1:continue
        unit="meters" if all(metric) else "inches"
        vals=[Decimal(m[1])*Decimal(FACTOR[u]) for m,u in zip(pieces,units,strict=True)]
        if len(set(vals))!=4:continue
        original=q["question"].strip()
        prompt=" ".join(t for t in (q["hint"].strip(),original,"Express the answer in "+unit+".") if t)
        item=packed("scienceqa:train:"+ix,prompt,q["choices"],vals,vals[q["answer"]],"science",
            source_split="train",source_unit=unit,author_question=original,author_hint=q["hint"],author_answer_index=q["answer"])
        yield ("metric" if all(metric) else "customary"),item,original


def tables():
    f=Path("outputs/pinned-tabmwp/problems_train.json");assert hash_file(f)==TAB_HASH
    for ix,q in read(f).items():
        raw=q["choices"]
        if not raw or len(raw)!=4 or q["answer"] not in raw:continue
        vals=[scalar_forms.scalar(v) for v in raw]
        if None in vals or len(set(vals))!=4:continue
        text="\n".join(t for t in ((q["table_title"] or "").strip(),q["table"].strip(),q["question"].strip(),
                                     "Answer unit: "+q["unit"]+"." if q["unit"] else "") if t)
        if not q["table"].strip() or CHOICES in text:continue
        item=packed("tabmwp:train:"+ix,text,raw,vals,vals[raw.index(q["answer"])],"math",
                    source_split="train",source_unit=q["unit"],author_question=q["question"])
        yield "table",item,text


def run(root):
    src=root/ROOT/"sciq";word=src/"word-numbers";out=root/ROOT/"range-training";out.mkdir(exist_ok=True)
    previous=read(root/"mmlu-next-action-training/AUDIT.json");base=read(src/"REGISTRATION.json")
    files={**previous["comparison_hashes"],**base["additional_comparisons"]}
    for path in (src/"train.jsonl",word/"training.jsonl",word/"development.jsonl"):
        files[str(path.relative_to(root))]=hash_file(path)
    # Include all prior action training and all retrospective TabMWP author train/dev rosters if present.
    for path in root.glob("**/cohort*.jsonl"):
        if "next-author-numeric-reserve" in path.parts:continue
        files[str(path.relative_to(root))]=hash_file(path)
    used={};seen_ids=set()
    for rel,h in files.items():
        path=root/rel;assert hash_file(path)==h
        for q in lines(path):
            st=stem(q["question"]);seen_ids.add(q["id"]);used[q["id"]]=SOURCE.overlap.trigrams(st)
    arc=root/"arc-author-train-numeric-development/cohort-ARC-Challenge.jsonl";arc_rows=lines(arc)
    sciq=lines(src/"train.jsonl")+lines(word/"training.jsonl")
    targets=np.stack([features(q["question"])[1] for q in arc_rows])
    train=np.stack([features(q["question"])[1] for q in sciq])
    outside=np.any((targets<train.min(0))|(targets>train.max(0)),axis=1)
    assert outside.sum()==15
    pool={};grams={};prompts={};counts=Counter()
    for group,q,st in [*science(),*tables()]:
        counts[group]+=1
        k=q["id"]
        if k in seen_ids:continue
        pool[k]=(group,q);grams[k]=SOURCE.overlap.trigrams(" ".join(st.split()));prompts[k]=SOURCE.overlap.trigrams(stem(q["question"]))
    near=SOURCE.overlap.nearest(used,grams);other=SOURCE.overlap.nearest(used,prompts)
    cut=SOURCE.overlap.CUTOFF
    keys=[k for k in pool if grams[k] and max(near[k][1],other[k][1])<cut]
    eligible=Counter(pool[k][0] for k in keys)
    # Robustly scale feature distances using source data only; do not use target answers or results.
    jointly=np.vstack([train,*[features(pool[k][1]["question"])[1] for k in keys]])
    scale=np.maximum(np.quantile(jointly,.9,axis=0)-np.quantile(jointly,.1,axis=0),.1)
    chosen=[];trg=targets[outside]
    for group,limit in (("metric",8),("customary",8),("table",16)):
        available=[k for k in keys if pool[k][0]==group]
        for i in range(limit):
            ranked=sorted(available,key=lambda k:(np.linalg.norm((features(pool[k][1]["question"])[1]-trg[i%len(trg)])/scale),k))
            for k in ranked:
                if all(len(grams[k]&grams[j])<cut*len(grams[k]|grams[j]) and len(prompts[k]&prompts[j])<cut*len(prompts[k]|prompts[j]) for j in chosen):
                    chosen.append(k);available.remove(k);break
            else:break
    chosen.sort(key=lambda k:sha256(("range-training-1/"+k).encode()).digest())
    text="".join(json.dumps(dict(pool[k][1],training_group=pool[k][0]),ensure_ascii=False)+"\n" for k in chosen)
    roster=out/"training.jsonl"
    if roster.exists():assert roster.read_text()==text
    else:roster.write_text(text)
    x=np.vstack([train,*[features(pool[k][1]["question"])[1] for k in chosen]])
    outside_new=np.any((targets<x.min(0))|(targets>x.max(0)),axis=1)
    stats=dict(before=int(outside.sum()),after=int(outside_new.sum()),n=len(targets))
    reg=dict(runner=hash_file(Path(__file__)),sources=dict(scienceqa_revision=REV,scienceqa_files=HASHES,
        scienceqa_url="https://scienceqa.github.io/",scienceqa_license="CC BY-NC-SA 4.0",tabmwp=read(Path("outputs/pinned-tabmwp/problems_train.source.json"))),
        independent=False,scope="Author train only, select using features of the 15 out-of-range exposed ARC training prompts. Exact length conversion, no ScienceQA lecture, solution or images. Table tasks retain the complete original table. Compare all current roster stems, including the 105 prompt-only references. Use two seeds, four physical arms. Author order and unique numeric choices preserved.",
        comparisons=files,qualified=counts,eligible=eligible,near_cutoff=cut,max_prior_similarity=max(max(near[k][1],other[k][1]) for k in chosen),
        selected=Counter(pool[k][0] for k in chosen),coverage=stats,roster_sha256=hash_file(roster),seeds=[103303,103307])
    register(out/"REGISTRATION.json",json.loads(json.dumps(reg)))
    print(counts,eligible,reg["selected"],stats,reg["max_prior_similarity"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
