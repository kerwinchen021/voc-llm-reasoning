"""Recover author choices written as exact English cardinal numbers from SciQ train."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import CHOICES, SOURCE, packed
from stage_sciq_numeric_training import FILE, SHA, stem

SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
CARDINALS = {word:i for i, word in enumerate(SMALL)}
for i, word in enumerate(TENS, 2):
    CARDINALS[word] = 10*i
    CARDINALS.update({word+" "+SMALL[u]: 10*i+u for u in range(1,10)})


def cardinal(raw):
    word = " ".join(raw.strip().lower().replace("-", " ").split())
    if re.fullmatch(r"(?:0|[1-9][0-9]{0,3})", raw.strip()):
        return int(raw)
    return CARDINALS.get(word) if re.fullmatch(r"[a-z]+(?:[ -][a-z]+)?", raw.strip().lower()) else None


def run(root):
    src = root / "short-option-rotation-development/mmlu-transfer/science-training/sciq"
    out = src / "word-numbers"
    out.mkdir(exist_ok=True)
    base = read(src/"REGISTRATION.json")
    refs = checked_batch(root/"mmlu-next-action-training/AUDIT.json",base["previous_index"])["comparison_hashes"]
    used = {}
    for rel,h in {**refs, **base["additional_comparisons"], str((src/"train.jsonl").relative_to(root)):base["roster"]}.items():
        path=root/rel
        assert hash_file(path)==h
        for q in map(json.loads,path.read_text().splitlines()):
            used[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    path=Path.home()/"Library/Application Support/VoC Runtime/source-cache/SciQ.zip"
    assert hash_file(path)==SHA
    with ZipFile(path) as z:
        raw=z.read(FILE)
    assert sha256(raw).hexdigest()==base["member_sha256"]
    candidates, grams = {}, {}
    for i, q in enumerate(json.loads(raw)):
        k=f"sciq:train:{i}"
        if k in used: continue
        choices=[q[key].strip() for key in ("distractor1","distractor2","distractor3","correct_answer")]
        if not any(re.match("[a-zA-Z]",v) for v in choices): continue
        values=[cardinal(s) for s in choices]
        question=" ".join(q["question"].split())
        if None in values or len(set(values))!=4 or not question or CHOICES in question: continue
        order=sorted(range(4),key=lambda j:sha256(f"sciq-option-v1|{k}|{values[j]}".encode()).digest())
        candidates[k]=packed(k,question,[choices[j] for j in order],[values[j] for j in order],values[-1],"science",
                             source_split="train",source_form="English cardinal")
        grams[k]=SOURCE.overlap.trigrams(question)
    near=SOURCE.overlap.nearest(used,grams)
    ordered=sorted(candidates,key=lambda k:sha256(("sciq-word-groups-v1|"+k).encode()).digest())
    kept=[];excluded={}
    cut=SOURCE.overlap.CUTOFF
    for k in ordered:
        if not grams[k] or near[k][1]>=cut:
            excluded[k]=near[k];continue
        duplicate=next((j for j in kept if len(grams[k]&grams[j])>=cut*len(grams[k]|grams[j])),None)
        if duplicate:
            excluded[k]=[duplicate,"within"];continue
        kept.append(k)
    assert len(kept)>=48
    # Reserve every fourth example in the label-independent hash order before inference.
    roles={"development":[k for i,k in enumerate(kept) if i%4==0],"training":[k for i,k in enumerate(kept) if i%4!=0]}
    files={}
    for name,ids in roles.items():
        path=out/(name+".jsonl")
        text="".join(json.dumps(candidates[k],ensure_ascii=False)+"\n" for k in ids)
        if path.exists(): assert path.read_text()==text
        else: path.write_text(text)
        files[name]=hash_file(path)
    report=dict(source=hash_file(src/"REGISTRATION.json"),rotation=hash_file(src/"disputed-trace/ROTATIONS.json"),
        source_url=base["source_url"],author_member=FILE,runner=hash_file(Path(__file__)),candidate_count=len(candidates),
        deduplicated=len(kept),highest_overlap=max(near[k][1] for k in kept),cut=cut,excluded=excluded,rosters=files,
        counts={name:len(v) for name,v in roles.items()},seeds=[103303,103307],independent=False,
        rule="Only SciQ author train; at least one spelled cardinal 0..99, four exact distinct integer values; no new distractors or author support. Token-independent hash ordering, every fourth kept ID is separate development, no model output used for split. Training rows can pay for alternative readouts; development can compare frozen early and Original70. Do not transfer the previous unsuccessful nested selector to ARC.")
    reg=out/"REGISTRATION.json"
    if reg.exists():assert read(reg)==report
    else:atomic(reg,report)
    print(report["counts"],"excluded",len(excluded),"highest overlap",report["highest_overlap"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
