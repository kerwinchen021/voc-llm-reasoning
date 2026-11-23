"""Build a private batch replay from matched physical traces and audited ledgers."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

from mmlupro_route_confirmation import REG, SEEDS
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc


def measure(rows, batch, inputs):
    correct=sum(int(row["correct"]) for row in rows)
    assert sum(row["output_tokens"] for row in rows)==batch["generated"]
    assert sum(inputs)==batch["submitted"]
    return dict(n=len(rows),correct=correct,generated=batch["generated"],inputs=batch["submitted"],
                total=batch["generated"]+batch["submitted"],seconds=batch["wall"])


def append_counter(running, frame):
    for key,value in frame.items():
        running[key]=running.get(key,0)+value
    return dict(running)


def actual_answer(row):
    answer=row["raw"].get("answer")
    if answer:
        return answer["text"]
    return row["original_state"]["text"]


def payload(root):
    old=root/"mmlupro-477-route-confirmation"
    fast=root/"mmlupro-477-full-batch-development"
    old_audit,fast_audit=(read(p/"AUDIT.json") for p in (old,fast))
    assert set(old_audit["verified_batches"])==set(fast_audit["batch_hashes"])
    accounting=audit_v60(root)
    cohort=list(map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines()))
    questions={q["id"]:q for q in cohort}
    playback={str(seed):{"frames":[],"original":{},"short":{}} for seed in SEEDS}
    seen=set()
    for name,expected in sorted(fast_audit["batch_hashes"].items()):
        p,q=(holder/"batches"/name for holder in (old,fast))
        assert [portable_voc.hash_file(x) for x in (p,q)]==[old_audit["verified_batches"][name],expected]
        a,b=read(p),read(q)
        ids,seed=a["ids"],a["seed"]
        assert (ids,seed)==(b["ids"],b["seed"])
        reference=a["arms"]["original70"]
        replay=playback[str(seed)]
        original=measure(reference["rows"],reference,[r["input_tokens_submitted"] for r in reference["rows"]])
        short=measure(b["rows"],b,accounting[name])
        states=[]
        for i,(qid,left,right) in enumerate(zip(ids,reference["rows"],b["rows"],strict=True)):
            assert (qid,seed)==(left["problem_id"],left["seed"])==(right["id"],right["seed"])
            assert (qid,seed) not in seen
            seen.add((qid,seed))
            row=questions[qid]
            states.append(dict(id=qid,question=row["question"],answer=row["answer"],
              original=dict(correct=bool(left["correct"]),text=actual_answer(left),action=left["original_action"],
                  generated=left["output_tokens"],total=left["output_tokens"]+left["input_tokens_submitted"]),
              short=dict(correct=bool(right["correct"]),text=right["accepted"],action=right["route"],
                  generated=right["output_tokens"],total=right["output_tokens"]+accounting[name][i])))
        replay["frames"].append(dict(group=name.split("-",1)[0],batch={"original":original,"short":short},
                   cumulative={"original":append_counter(replay["original"],original),
                               "short":append_counter(replay["short"],short)},states=states))
    for seed,data in playback.items():
        expected=old_audit["by_seed"][seed]["original70"]
        original,short=data.pop("original"),data.pop("short")
        assert len(data["frames"])==60 and original["n"]==short["n"]==expected["questions"]==477
        assert original["correct"]==expected["correct"]
        assert short["correct"]==fast_audit["by_seed"][seed]["v60_readout_correct"]
        assert isclose(original["total"]/477,expected["total_per_question"])
        assert isclose(original["seconds"]/477,expected["seconds_per_question"])
    assert len(seen)==954
    sources={str(x.relative_to(root)):sha256(x.read_bytes()).hexdigest() for x in (old/"AUDIT.json",fast/"AUDIT.json")}
    return dict(scope="477 道已用于开发的 MMLU-Pro 题，两种子与两条实测策略，100% 真实批次记录。",seeds=playback,
        source_audits=sources)


if __name__=="__main__":
    root,template,target=map(Path,sys.argv[1:])
    raw=json.dumps(payload(root),ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    markup=template.read_text()
    assert markup.count("__PLAYBACK_DATA__")==1
    target.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp=target.with_suffix(".next")
    tmp.write_text(markup.replace("__PLAYBACK_DATA__",raw))
    tmp.chmod(0o600)
    tmp.replace(target)
    print(f"Verified 120 measured batches and 954 states; {target.stat().st_size:,} bytes.")
