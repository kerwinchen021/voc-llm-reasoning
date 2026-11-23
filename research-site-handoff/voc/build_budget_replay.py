"""Publish a self-contained, owner-only replay from the 32 verified run receipts."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import freeze_abstention_budget as train
from audit_abstention_budget import core_program
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_abstention_budget import ARMS
from run_common_menu_q import outcome


def build(root, template, output):
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32"
    out=study/"live";report=read(out/"VERIFIED.json");ids=read(study/"REGISTRATION.json")["ids"]
    assert hash_file(train.MATHQA)==read(study/"FROZEN.json")["source_hash"]
    with ZipFile(train.MATHQA) as z:
        author=json.loads(z.read("train.json"))
    items=[dict(train.question(author,k),seeds={}) for k in ids]
    for seed in train.SEEDS:
        totals={arm:[0,0,0] for arm in ARMS}
        for block in range(4):
            for arm in ARMS:
                p=out/f"{block}-{seed}-{arm}.json"
                assert hash_file(p)==report["receipts"][p.name]
                receipt=read(p)
                for q in items[block*8:block*8+8]:
                    row=receipt["rows"][q["id"]];code=row["code"]
                    if code==2:
                        text=row["program"]["text"];values=core_program(q,row["program"])
                    else:
                        result=row["result"];values=outcome(q,result)
                        text=(result["raw"]["raw"]["answer"] or {}).get("text","") if code==1 else result["result"]["text"]
                    if "bill" in row:
                        values=[values[0],values[1]+row["bill"][0],values[2]+row["bill"][1]]
                    totals[arm]=[a+b for a,b in zip(totals[arm],values,strict=True)]
                    rec=dict(code=code,text=text,metrics=values,cumulative=totals[arm],seconds=receipt["seconds"])
                    if arm=="learned":
                        rec.update(readChoices=[d["choice"]+1 for d in row["draws"]],proposal=row["program"]["text"],bill=row["bill"])
                    q["seeds"].setdefault(str(seed),{})[arm]=rec
        assert totals==report["by_seed"][str(seed)]["totals"]
    data=dict(version="abstention-budget-"+hash_file(study/"FROZEN.json")[:12],source=hash_file(out/"VERIFIED.json"),
              items=[{k:r[k] for k in ("id","question","answer","seeds")} for r in items])
    payload=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(template.read_text().replace("__PAYLOAD__",payload))
    print(len(items),hash_file(output))


if __name__=="__main__":build(*(Path(x).resolve() for x in sys.argv[1:]))
