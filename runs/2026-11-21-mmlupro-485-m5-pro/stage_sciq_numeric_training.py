"""Freeze four comparable author-provided choices from SciQ's training split."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json
import re
import sys
from urllib.request import urlopen

from mmlupro_blind_option_vectors import atomic
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import CHOICES,SOURCE,option,packed,scalar_forms

URL="https://s3-us-west-2.amazonaws.com/ai2-website/data/SciQ.zip"
SHA="7f3312f6ac6b09970b32942d106a8c44ec0dad46a0369f17d635aff8e348a87c"
FILE="SciQ dataset-2 3/train.json"


def stem(text):
    return re.sub(r"\s+Express the answer in [^.]{1,60}\.\s*$","",text.rsplit(CHOICES,1)[0]).strip()


def run(root):
    archive=Path.home()/"Library/Application Support/VoC Runtime/source-cache/SciQ.zip"
    if not archive.exists():
        payload=urlopen(URL,timeout=30).read();assert sha256(payload).hexdigest()==SHA
        archive.parent.mkdir(exist_ok=True,parents=True);archive.write_bytes(payload)
    assert hash_file(archive)==SHA
    with ZipFile(archive) as z:
        content=z.read(FILE);source=json.loads(content);assert len(source)==11679
        lic=z.read("SciQ dataset-2 3/license.txt").decode("utf-8","replace")
    previous=read(root/"mmlu-next-action-training/AUDIT.json")["comparison_hashes"]
    extrapaths=[root/"mmlu-author-nontest-development/cohort1151.jsonl",root/"mmlu-next-action-training/cohort.jsonl"]
    used={}
    for rel,h in dict(previous,**{str(p.relative_to(root)):hash_file(p) for p in extrapaths}).items():
        path=root/rel;assert hash_file(path)==h
        for q in map(json.loads,path.read_text().splitlines()):
            used[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    data={};grams={};invalid=Counter()
    for index,r in enumerate(source):
        key=f"sciq:train:{index}";question=" ".join(r["question"].split())
        choices=[r["distractor1"],r["distractor2"],r["distractor3"],r["correct_answer"]]
        vals=[scalar_forms.scalar(str(x)) for x in choices];unit=""
        if None in vals:
            parsed=[option(str(x)) for x in choices]
            if None in parsed or len({v[1] for v in parsed})!=1:
                invalid["noncomparable"]+=1;continue
            vals=[v[0] for v in parsed];unit=parsed[0][1]
        if len(set(vals))!=4 or not question or CHOICES in question:invalid["ambiguous"]+=1;continue
        ans=vals[-1]
        order=sorted(range(4),key=lambda i:sha256(("sciq-option-v1|"+key+"|"+str(vals[i])).encode()).digest())
        prompt=question+(f" Express the answer in {unit}." if unit else "")
        data[key]=packed(key,prompt,[choices[i] for i in order],[vals[i] for i in order],ans,"science",
                         source_split="train",source_unit=unit)
        grams[key]=SOURCE.overlap.trigrams(question)
    near=SOURCE.overlap.nearest(used,grams);cut=SOURCE.overlap.CUTOFF
    ids=[];dropped={}
    for k in sorted(data,key=lambda i:sha256(("sciq-training-v1|"+i).encode()).digest()):
        if not grams[k] or near[k][1]>=cut:dropped[k]=near[k];continue
        if any(len(grams[k]&grams[j])>=cut*len(grams[k]|grams[j]) for j in ids):
            invalid["within_source_duplicate"]+=1;continue
        ids.append(k)
    folder=root/"short-option-rotation-development/mmlu-transfer/science-training/sciq";folder.mkdir(exist_ok=True)
    ro=folder/"train.jsonl";text="".join(json.dumps(data[k],ensure_ascii=False)+"\n" for k in ids)
    if ro.exists():assert text==ro.read_text()
    else:ro.write_text(text)
    summary=dict(independent=False,runner=hash_file(Path(__file__)),source_url=URL,source_archive_sha256=SHA,source_member=FILE,
        member_sha256=sha256(content).hexdigest(),license_excerpt=lic.splitlines()[0],license_sha256=sha256(lic.encode()).hexdigest(),
        author_training=len(source),numeric_comparable=len(data),usable=len(ids),excluded=dropped,rejected=invalid,
        nearest_threshold=cut,max_similarity_to_comparisons=max(near[k][1] for k in ids),archive_role="author training only",
        previous_index=hash_file(root/"mmlu-next-action-training/AUDIT.json"),additional_comparisons={str(p.relative_to(root)):hash_file(p) for p in extrapaths},
        answer_slots=Counter(options.index(q["answer"]) for k in ids for q in [data[k]] for options in [q["question"].rsplit(CHOICES,1)[1].removesuffix(". Give the numerical value.").split(", ")]),
        roster=hash_file(ro),pilot=ids[:8],
        scope="SciQ from Allen Institute for AI. Only the author train.json member was opened. Four distinct exact numeric alternatives, with a common unit where applicable. No support passage or explanatory answer field is given to the model. Present options in a deterministic label-independent hash order. Gold is kept only for local grading. Remove exact/near duplicates to earlier development and reserved prompt-only references and among this pool. No model run in this registration.")
    atomic(folder/"REGISTRATION.json",summary)
    print(len(source),len(data),len(ids),invalid,summary["answer_slots"])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
