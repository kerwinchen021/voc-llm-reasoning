"""Freeze numeric ARC train questions after screening against prior and sealed prompts."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from reserve_next_author_numeric import ARC_REVISION, pack_row
from reserve_fresh_numeric_panels import CHOICES, SOURCE, option, scalar_forms, select
from mmlupro_blind_option_vectors import atomic
import portable_voc

DIGESTS={"ARC-Challenge":"e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb",
         "ARC-Easy":"b315db8a4be597dc7daa50a4e70d48dd7c990c32085629e6ccd8c926beaa80b5"}


def acquire(folder,panel):
    filename=f"{panel}/train-00000-of-00001.parquet"
    url=f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{ARC_REVISION}/{filename}"
    target=folder/f"{panel}-train.parquet"
    if not target.is_file():
        with TemporaryDirectory(dir=folder) as work:
            tmp=Path(work)/target.name
            subprocess.run(["curl","-fsSL","--retry","2","--max-time","60","-o",str(tmp),url],check=True)
            assert portable_voc.hash_file(tmp)==DIGESTS[panel]
            tmp.replace(target)
    assert portable_voc.hash_file(target)==DIGESTS[panel]
    return target,url


def run(root):
    out=root/"arc-author-train-numeric-development";out.mkdir(exist_ok=True)
    protocol=root/"mmlu-blind-fusion-holdout-protocol"
    files=json.loads((protocol/"PROTOCOL.json").read_text())["panels"]
    previous=SOURCE.previous_prompts();norm=set();hashes={}
    def register(path):
        for r in map(json.loads,path.read_text().splitlines()):
            stem=r["question"].rsplit(CHOICES,1)[0]
            previous[r["id"]]=SOURCE.overlap.trigrams(stem);norm.add(" ".join(stem.lower().split()))
        hashes[path.name if path.parent==protocol else path.parent.name+"/"+path.name]=portable_voc.hash_file(path)
    for p in files.values():
        f=protocol/p["file"]
        assert portable_voc.hash_file(f)==p["prompts_sha256"]
        register(f)
    for f in sorted(root.glob("*/cohort*.jsonl")):
        if f.parent!=out and f.parent.name not in ("next-author-numeric-reserve","mmlu-author-nontest-development"):register(f)
    seen_count=len(previous);groups={}
    for panel in DIGESTS:
        raw,url=acquire(out,panel)
        records=SOURCE.pq.read_table(raw).to_pylist()
        pool={};stems={}
        for r in records:
            choice=r["choices"];labels=choice["label"];offered=choice["text"]
            if not 3<=len(labels)==len(offered) or len(set(labels))!=len(labels) or r["answerKey"] not in labels:continue
            values=[scalar_forms.scalar(v) for v in offered];unit=""
            if None in values:
                parsed=[option(v) for v in offered]
                if None in parsed or len({u for _,u in parsed})!=1:continue
                values=[v for v,_ in parsed];unit=parsed[0][1]
            qid=f"arc:{panel}:train:{r['id']}"
            item=pack_row(qid,r["question"],offered,values,labels.index(r["answerKey"]),"science","train",unit)
            if item and qid not in previous:
                row,stem=item
                if " ".join(stem.lower().split()) not in norm:
                    pool[qid]=row;stems[qid]=stem
        keys,_=select(pool,stems,previous,panel+"-author-train")
        payload="".join(json.dumps(pool[k],ensure_ascii=False)+"\n" for k in keys)
        dest=out/f"cohort-{panel}.jsonl"
        if dest.exists() and dest.stat().st_size:assert dest.read_text()==payload
        else:dest.write_text(payload)
        for k in keys:
            previous[k]=SOURCE.overlap.trigrams(stems[k]);norm.add(" ".join(stems[k].lower().split()))
        bank_file=root/"mmlu-author-nontest-development"/"cohort.jsonl"
        bank_file=root/"mmlu-author-nontest-development"/json.loads((bank_file.parent/"EXPOSURE_AUDIT.json").read_text())["cohort"]
        unrun={v["id"]:SOURCE.overlap.trigrams(v["question"].rsplit(CHOICES,1)[0]) for v in map(json.loads,bank_file.read_text().splitlines())}
        bank_matches=SOURCE.overlap.nearest(unrun,{k:SOURCE.overlap.trigrams(stems[k]) for k in keys})
        groups[panel]=dict(mmlu_bank_matches={k:pair for k,pair in bank_matches.items() if pair[1]>=SOURCE.overlap.CUTOFF},source_url=url,source_sha256=DIGESTS[panel],author_train=len(records),eligible_before_near_dedup=len(pool),
                           n=len(keys),file=dest.name,roster_sha256=sha256(payload.encode()).hexdigest())
    atomic(out/"AUDIT.json",dict(independent=False,training_split_only=True,model_run=False,revision=ARC_REVISION,panels=groups,
        previous_prompts=seen_count,comparison_files=hashes,near_duplicate_cutoff=SOURCE.overlap.CUTOFF,
        runner_sha256=portable_voc.hash_file(Path(__file__)),scope="Keep author numeric questions with distinct scalar choices and unique grader answer. Use only text and IDs of sealed test prompts for duplicate screening. No independent gold or output accessed."))
    print(groups)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
