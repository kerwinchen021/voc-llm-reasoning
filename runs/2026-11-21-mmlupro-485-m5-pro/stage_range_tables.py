"""Add untouched author-training schedules using the project's exact clock/duration representation."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from collect_sciq_word_reviews import register
from fit_science_entry_q import features
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import CHOICES,SOURCE,packed,minutes_since_midnight,duration_in_minutes
from stage_range_training import ROOT,TAB_HASH,lines
from stage_sciq_numeric_training import stem


def run(root):
    src=root/ROOT;initial=src/"range-training";first=read(initial/"REGISTRATION.json");base=lines(initial/"training.jsonl")
    assert hash_file(initial/"training.jsonl")==first["roster_sha256"]
    out=src/"range-training-mixed";out.mkdir(exist_ok=True)
    used={};ids=set()
    for rel,h in first["comparisons"].items():
        f=root/rel;assert hash_file(f)==h
        for q in lines(f):
            ids.add(q["id"]);used[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    for q in base:used[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    raw=Path("outputs/pinned-tabmwp/problems_train.json");assert hash_file(raw)==TAB_HASH
    pool={};grams={};kind={}
    for ix,v in read(raw).items():
        c=v["choices"];k="tabmwp:train:"+ix
        if not c or len(c)!=4 or v["answer"] not in c or k in ids:continue
        for label,convert,instruction in [("clock",minutes_since_midnight,"Give the selected time as minutes since midnight."),("duration",duration_in_minutes,"Give the selected duration in minutes.")]:
            vals=[convert(s) for s in c]
            if None not in vals and len(set(vals))==4:break
        else:continue
        body="\n".join(t for t in ((v["table_title"] or "").strip(),v["table"].strip(),v["question"].strip()) if t)
        if not v["table"].strip() or CHOICES in body:continue
        row=packed(k,body+"\n"+instruction,c,vals,vals[c.index(v["answer"])],"math",source_split="train",source_unit="minutes",
                   training_group="table",representation=label,author_question=v["question"])
        pool[k]=row;grams[k]=SOURCE.overlap.trigrams(body);kind[k]=label
    near=SOURCE.overlap.nearest(used,grams);cut=SOURCE.overlap.CUTOFF
    eligible=[k for k in pool if grams[k] and near[k][1]<cut]
    sci=lines(src/"sciq/train.jsonl")+lines(src/"sciq/word-numbers/training.jsonl")
    train=np.stack([features(q["question"])[1] for q in sci]);arc=lines(root/"arc-author-train-numeric-development/cohort-ARC-Challenge.jsonl")
    targets=np.stack([features(q["question"])[1] for q in arc]);outside=(targets<train.min(0))|(targets>train.max(0))
    z={k:features(pool[k]["question"])[1] for k in eligible};source=np.vstack([train,*z.values()])
    scale=np.maximum(np.quantile(source,.9,axis=0)-np.quantile(source,.1,axis=0),.1)
    wanted=targets[outside.any(axis=1)];chosen=[]
    for i in range(16):
        rank=sorted(eligible,key=lambda k:(np.linalg.norm((z[k]-wanted[i%len(wanted)])/scale),k))
        for k in rank:
            if all(len(grams[k]&grams[j])<cut*len(grams[k]|grams[j]) for j in chosen):
                chosen.append(k);eligible.remove(k);break
        else:break
    assert chosen
    full=base+[pool[k] for k in chosen]
    full.sort(key=lambda q:sha256(("range-mixed-v1/"+q["id"]).encode()).digest())
    payload="".join(json.dumps(q,ensure_ascii=False)+"\n" for q in full);dest=out/"training.jsonl"
    if dest.exists():assert dest.read_text()==payload
    else:dest.write_text(payload)
    expanded=np.vstack([train,*[features(q["question"])[1] for q in full]])
    report=dict(training_only=True,runner=hash_file(Path(__file__)),initial=hash_file(initial/"REGISTRATION.json"),
        table_train_sha256=TAB_HASH,table_eligible_before_near=len(pool),selected=Counter(q["training_group"] for q in full),
        table_forms=Counter(kind[k] for k in chosen),max_table_similarity=max(near[k][1] for k in chosen),roster_sha256=hash_file(dest),
        outside_arc_before=int(outside.any(axis=1).sum()),outside_arc_after=int(((targets<expanded.min(0))|(targets>expanded.max(0))).any(axis=1).sum()),
        scope="Add only complete author training tables with four original clock or duration choices under the pre-existing project representation. Select by prompt-only distance, dedup by full table+question. Ranges are marginal coverage only. ARC measurements remain exposed development.")
    register(out/"REGISTRATION.json",json.loads(json.dumps(report)))
    print(report)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
