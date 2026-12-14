"""Train on verified long-path rescues while holding complete pilot batches out."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from short_finalizer_adapter import DEVELOPMENT, question_group, read, registered_cohort, write
import short_finalizer_preference
import portable_voc
from voc_baseline.grading import extract_answer, grade_answer


def collect(root, previous, out):
    source=previous/"full_development"
    audit=read(source/"AUDIT.json")
    probe=read(previous/"paired_probe"/"AUDIT.json")
    original=root/"mmlupro-477-route-confirmation"
    base=read(original/"AUDIT.json")
    mid=root/"mmlupro-477-full-batch-development"
    mid_audit=read(mid/"AUDIT.json")
    dataset,questions=registered_cohort(DEVELOPMENT)
    reserve=portable_voc.PROJECT/"mmlupro-common-unit-choices-v1"/"cohort847.jsonl"
    exposure=read(reserve.with_name("EXPOSURE_AUDIT.json"))
    assert portable_voc.hash_file(reserve)==exposure["cohort_sha256"]
    withheld={q for name in probe["batches"] for q in read(source/"batches"/name)["ids"]}
    assert len(withheld)==128
    held_groups={question_group(questions[q]["question"]) for q in withheld}
    sealed_ids=set()
    for line in reserve.read_text().splitlines():
        q=json.loads(line)
        sealed_ids.add(q["id"])
        held_groups.add(question_group(q["question"]))

    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    eos=read(portable_voc.MODEL.with_name("generation_config.json"))["eos_token_id"]
    def encode(text):
        return tokenizer.encode(text,add_special_tokens=False).ids
    terminator,=encode("<|im_end|>")
    end_think,=encode("</think>")
    ordinary_close=encode("\n</think>\n\n")
    completed_close=encode("\n\n")

    def observed(answer, q, correct):
        if not answer or answer["finish_reason"]=="length":
            return None
        text=answer["text"]
        if "\\boxed{" not in text or not extract_answer(text):
            return None
        if grade_answer(text,q["answer"],q["grader"]).correct!=correct:
            return None
        ids=answer["token_ids"]
        if 5<=len(ids)<=384:
            return ids if ids[-1] in eos else ids+[terminator]
        return None

    hard={}
    for name,digest in audit["batch_hashes"].items():
        a,b,c=(original/"batches"/name,source/"batches"/name,mid/"batches"/name)
        assert portable_voc.hash_file(a)==base["verified_batches"][name]
        assert portable_voc.hash_file(b)==digest
        assert portable_voc.hash_file(c)==mid_audit["batch_hashes"][name]
        if name in probe["batches"]:
            continue
        old,new,control=map(read,(a,b,c))
        assert (old["ids"],old["seed"])==(new["ids"],new["seed"])==(control["ids"],control["seed"])
        for q,x,y,z in zip(new["ids"],old["arms"]["original70"]["rows"],new["rows"],
                           control["rows"],strict=True):
            assert all((item["problem_id"],item["seed"])==(q,new["seed"]) for item in (x,y,z))
            problem=questions[q]
            group=question_group(problem["question"])
            if not x["correct"] or y["correct"] or q in withheld or q in sealed_ids or group in held_groups:
                continue
            pos=observed(x["raw"].get("answer"),problem,True)
            options=[a for a in (observed(y.get("answer"),problem,False),
                                 observed(z.get("answer"),problem,False)) if a]
            if not pos or not options:
                continue
            neg=min(options,key=lambda ids:abs(len(ids)-len(pos)))
            native=y["state"]["reasoning"]
            assert native==z["state"]["reasoning"]
            close=completed_close if native and native[-1]==end_think else ordinary_close
            prefix=y["state"]["prompt"]+native+close
            if len(prefix)+max(len(pos),len(neg))>1152:
                continue
            pair={
                "id":q,"prefix":prefix,"preferred":pos,"rejected":neg,
                "length_difference":abs(len(pos)-len(neg)),"group":group,"batch":name,
            }
            if group not in hard or pair["length_difference"]<hard[group]["length_difference"]:
                hard[group]=pair

    memory=read(previous/"DATA_AUDIT.json")
    previous_lists={}
    for split,stats in memory["fits"].items():
        archive=previous/(split+".json")
        assert portable_voc.hash_file(archive)==stats["sha256"]
        previous_lists[split]=read(archive)
    splits={"train":[],"valid":[]}
    for group, example in sorted(hard.items()):
        key=sha256(("hard-finalizer-v1|"+group).encode()).digest()[0]
        label="valid" if key%7==0 else "train"
        splits[label].append(example)
    assert len(splits["train"])>=35 and len(splits["valid"])>=5
    counts={name:len(rows) for name,rows in splits.items()}
    for name,entries in splits.items():
        reminder=sorted(previous_lists[name],key=lambda q:sha256(("hard-memory|"+q["id"]).encode()).digest())
        entries.extend(reminder[:len(entries)])
        assert len({row["id"] for row in entries})==len(entries)
        write(out/(name+".json"),entries)
    write(out/"DATA_AUDIT.json",{
        "predecessor":portable_voc.hash_file(previous/"TRAINING_AUDIT.json"),
        "code":portable_voc.hash_file(Path(short_finalizer_preference.__file__)),
        "builder":portable_voc.hash_file(Path(__file__)),
        "source":portable_voc.hash_file(source/"AUDIT.json"),
        "registered_cohort":portable_voc.hash_file(dataset),
        "protected_reservation":portable_voc.hash_file(reserve),
        "probe_ids_excluded":len(withheld),
        "fits":{name:{
            "count":len(rows),"hard_cases":counts[name],"sha256":portable_voc.hash_file(out/(name+".json")),
            "median_positive_length":float(np.median([len(r["preferred"]) for r in rows])),
        } for name,rows in splits.items()},
        "scope":"Teacher is an actually correct Original70 terminal trace on a previously exposed question "
                "where the compact preference arm failed. Use matched wrong tails when available. "
                "Mix an equal count of earlier supervised preference pairs. Protect all 128 test questions "
                "and the entire unused 847-question cohort by ID and number-masked question group.",
    })
    print(json.dumps(read(out/"DATA_AUDIT.json"),indent=2))


if __name__=="__main__":
    action, directory=sys.argv[1:]
    root=Path(directory)
    previous=root/"mmlupro-short-finalizer-preference-development"
    out=root/"mmlupro-short-finalizer-hard-development"
    out.mkdir(exist_ok=True)
    if action=="prepare":
        collect(root,previous,out)
    elif action=="train":
        short_finalizer_preference.train(previous,out)
    else:
        raise ValueError(action)
