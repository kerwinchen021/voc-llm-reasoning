"""Build the owner-only static replay from verified source receipts and the pinned tokenizer."""
from pathlib import Path
import json
import sys

from tokenizers import Tokenizer
from buy_native_answer import ROOT
from measure_capped_original_tail import source,FINAL_CAPS
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file


def build(root,template,output):
    study=root/ROOT/"range-training-mixed/original-pairs/stratified/capped-tail"
    au=read(study/"AUDIT.json");frozen=read(study/"FROZEN.json");policy=hash_file(study/"PURCHASE_FROZEN.json")
    assert frozen["training"]==hash_file(study/"AUDIT.json")
    cases,controls=map(set,zip(*frozen["pairs"],strict=True));bank,refs=source(root)
    tok=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")));pool={}
    for name,digest in au["receipts"].items():
        f,h,field=refs[name];orig=checked_batch(f,h);cs=(orig["arms"]["original"] if field=="arms" else orig["arm"])["rows"]
        raw=checked_batch(study/name,digest)
        for c in cs:
            k=c["problem_id"];s=str(c["seed"]);q=bank[k];r=raw["rows"][k]["initial128"];a=au["matrix"][k][s]
            item=pool.setdefault(k,dict(id=k,question=q["question"],gold=q["answer"],group="rescue" if k in cases else "control" if k in controls else "other",seeds={}))
            frames=[]
            for cap in FINAL_CAPS:
                v=r["results"][str(cap)];hit,g,t=a["variants"][f"initial128.{cap}"];assert g==v["gen"] and t==v["total"]
                frames.append(dict(cap=cap,kept=v["kept"],draft=tok.decode(r["ids"][:cap],skip_special_tokens=True),
                    answer=v["text"],hit=hit,gen=g,total=t,readout=v["readout"] is not None))
            item["seeds"][s]=dict(frames=frames,action=c["original_action"],original=a["original"],fixed=a["fixed16"],
                initial=tok.decode(c["original_state"]["reasoning"][:128],skip_special_tokens=True))
    assert len(pool)==47 and all(len(q["seeds"])==2 for q in pool.values())
    data=dict(version="native-answer-"+policy[:12],source=hash_file(study/"AUDIT.json"),items=sorted(pool.values(),key=lambda q:({"rescue":0,"control":1,"other":2}[q["group"]],q["id"])))
    text=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("&","\\u0026").replace("<","\\u003c").replace(">","\\u003e")
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(template.read_text().replace("__PAYLOAD__",text),encoding="utf-8")
    print(len(pool),hash_file(output))


if __name__=="__main__":build(*[Path(x).resolve() for x in sys.argv[1:]])
