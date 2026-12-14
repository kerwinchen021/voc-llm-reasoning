"""Identify actual four-option development prompts for paired short-after-native training."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import controls
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import CHOICES,SOURCE

SUBJECTS={"physics","chemistry","biology","high_school_physics","college_physics","conceptual_physics",
          "high_school_chemistry","college_chemistry","high_school_biology","college_biology","astronomy"}
# Precise physical and natural-science terms in the published question stem.
SCIENCE=re.compile(r"\b(?:protons?|neutrons?|electrons?|atomic (?:mass|number)|chromosomes?|alleles?|"
    r"wavelengths?|kinetic energy|potential energy|acceleration|gravitational|gravitational field|electric (?:current|charge|field)|"
    r"voltages?|circuit|molar (?:mass|concentration)|moles? of|half[- ]life|photosynthesis|radioactive|"
    r"tectonic|atmospheric pressure|refraction|speed of (?:light|sound)|focal length|amperes?|newtons?|joules?)\b",re.I)


def run(root):
    training=root/"mmlu-next-action-training";prior=read(training/"AUDIT.json")
    archive=root/"mmlu-author-nontest-development/cohort1151.jsonl";assert hash_file(archive)==prior["source_sha256"]
    used={}
    for n,h in prior["comparison_hashes"].items():
        p=root/n;assert hash_file(p)==h
        for q in map(json.loads,p.read_text().splitlines()):
            used[q["id"]]=SOURCE.overlap.trigrams(q["question"].rsplit(CHOICES,1)[0])
    queued={r["id"] for r in map(json.loads,(training/"cohort.jsonl").read_text().splitlines())}
    alias={v[0] for panel in read(root/"arc-author-train-numeric-development/AUDIT.json")["panels"].values() for v in panel["mmlu_bank_matches"].values()}
    candidates={};labels={}
    for q in map(json.loads,archive.read_text().splitlines()):
        k=q["id"];prompt=q["question"];subject=q.get("source_subject","")
        if k in used or k in alias or len(options(prompt))!=4:continue
        words=SCIENCE.findall(prompt.rsplit(CHOICES,1)[0]);matches=sorted({t.lower() for t in words})
        if subject not in SUBJECTS and not matches:continue
        candidates[k]=q;labels[k]=dict(source_subject=subject,match=matches)
    grams={k:SOURCE.overlap.trigrams(q["question"].rsplit(CHOICES,1)[0]) for k,q in candidates.items()}
    near=SOURCE.overlap.nearest(used,grams);cut=SOURCE.overlap.CUTOFF
    selected=[];overlap={}
    for k in sorted(candidates,key=lambda v:sha256(("science-short-source-v1/"+v).encode()).digest()):
        if not grams[k] or near[k][1]>=cut:overlap[k]=near[k][1];continue
        if any(len(grams[k]&grams[i])>=cut*len(grams[k]|grams[i]) for i in selected):continue
        selected.append(k)
    counts={};legacy_ids={}
    for src in ("477","485"):
        _,qs,_,_=controls(root,src)
        physical=[q for q in qs.values() if q["category"] in {"physics","chemistry","biology"}]
        counts[src]=dict(science=len(physical),options=Counter(len(options(q["question"])) for q in physical))
        legacy_ids[src]=[q["id"] for q in physical if len(options(q["question"]))==4]
    rows=[dict(id=k,question=candidates[k]["question"],published_split=candidates[k]["source_split"],
               queued=k in queued,**labels[k]) for k in selected]
    folder=root/"short-option-rotation-development/mmlu-transfer/science-training";folder.mkdir(exist_ok=True)
    payload="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    dest=folder/"prompts.jsonl"
    if dest.exists():assert dest.read_text()==payload
    else:dest.write_text(payload)
    atomic(folder/"SCREEN.json",dict(independent=False,runner=hash_file(Path(__file__)),bank=hash_file(archive),
        previous_exposure_index=hash_file(training/"AUDIT.json"),prompts=hash_file(dest),n=len(rows),
        author_subject=sum(r["source_subject"] in SUBJECTS for r in rows),keyword_only=sum(r["source_subject"] not in SUBJECTS for r in rows),
        already_queued=sum(r["queued"] for r in rows),splits=Counter(r["published_split"] for r in rows),
        candidate_near_exclusions=overlap,cutoff=cut,max_nearest=max((near[k][1] for k in selected),default=None),
        historical_author_science=counts,historical_four_choice_ids=legacy_ids,
        scope="Training roster only, chosen using prompt and official subject/split, no gold in the roster. Natural-science keyword screening is a proxy when the source lacks an author subject. Remove prior comparison IDs, ARC aliases, near duplicates to historic/105 prompt-only reserve and to each other. Some auxiliary questions were previously used in fitting the quantity extractor; this is training, never a test. Queue overlap is flagged. No model execution or GPU reservation."))
    print(len(rows),sum(r["source_subject"] in SUBJECTS for r in rows),sum(r["queued"] for r in rows),counts)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
