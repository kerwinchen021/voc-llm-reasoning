"""Combine the paid native early-stop numeric readout with paid question-only evidence."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def centered(scores):
    v=np.array(scores);v-=v.mean()
    return v/max(v.std(),1.e-8)


def evidence(draws,bias):
    out=np.zeros(4)
    for d in draws:
        out[d["order"]]+=np.array(d["logits"])-bias
    return centered(out)


def select(q,ro,entry,weight):
    scores=centered(ro["scores"])+weight*entry
    i=int(scores.argmax())
    return int(grade_answer(r"\boxed{"+options(q["question"])[i]+"}",q["answer"],q["grader"]).correct)


def run(root):
    folder=root/"short-option-rotation-development"
    entry_audit=read(folder/"ENTRY_GATE.json")
    calibration=read(folder/"LABEL_POSITION_AUDIT.json")
    bias=np.array(calibration["position_bias"])
    train={}
    for f,h in entry_audit["training_receipts"].items():
        b=checked_batch(folder/f,h)
        for k,d in b["rows"].items():
            assert k not in train
            train[k]=d
    panels,_=prepare(root)
    src=[(p,d) for k in ("old","fresh") for rs in panels[k].values() for p,d,_ in rs]
    extra=root/"additional-short-repair-development"
    audit=read(extra/"AUDIT.json")
    for section,name in zip(("old","fresh"),PANELS,strict=True):
        bank={q["id"]:q for q in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines())}
        for rel,h in audit["receipts"].items():
            if rel.startswith(section+"/"):
                b=checked_batch(extra/rel,h)
                src.extend((bank[k],d) for k,d in zip(b["ids"],b["draws"],strict=True))
    assert len(src)==192 and set(train)=={p["id"] for p,_ in src}
    native=root/"native-thinking-end-development";na=read(native/"AUDIT.json")
    rotations=read(folder/"AUDIT.json");prices=(0.,.125,.25,.5,1.,2.)
    out={}
    for count in (1,2,4):
        source_hits=Counter()
        for p,d in src:
            if not d["readout"]:
                continue
            e=evidence(train[p["id"]][:count],bias)
            for w in prices:source_hits[w]+=select(p,d["readout"],e,w)
        best=max(prices,key=lambda w:(source_hits[w],-w))
        stats=defaultdict(Counter)
        for path,items in panels["ARC-Challenge"].items():
            a=checked_batch(native/"batches"/path,na["receipts"][path])
            b=checked_batch(folder/path,rotations["receipts"][path])
            for (p,_,c),n,rot in zip(items,a["rows"],b["rows"],strict=True):
                assert p["id"]==n["id"]==rot["id"] and c["seed"]==n["seed"]==rot["seed"]
                assert p["id"] not in train
                draws=rot["readouts"]["entry"][:count]
                e=evidence(draws,bias);ro=n["readout"]
                assert select(p,ro,e,0)==n["correct"]
                for w in prices:
                    h=select(p,ro,e,w)
                    # Weight zero is the native-only comparator. Positive weights
                    # purchase the entry calls and retain the complete native bill.
                    gen=n["gen"]+(sum(x["generated"] for x in draws) if w else 0)
                    total=gen+n["sub"]+(sum(x["submitted"] for x in draws) if w else 0)
                    s=stats[f'{w}/{n["seed"]}']
                    s.update(n=1,correct=h,gen=gen,total=total,
                        fix=int(h>n["correct"]),spoil=int(h<n["correct"]),original_correct=int(c["correct"]),
                        original_gen=c["output_tokens"],original_total=c["input_tokens_submitted"]+c["output_tokens"])
        out[count]=dict(selected_source_weight=best,eligible_source_hits=source_hits,stats=stats)
        print(count,best,[(w,[stats[f'{w}/{s}']['correct'] for s in (103303,103307)]) for w in prices])
    atomic(folder/"NATIVE_COMBINATION.json",dict(independent=False,runner=hash_file(Path(__file__)),
        native_source=hash_file(native/"AUDIT.json"),entry_source=hash_file(folder/"ENTRY_GATE.json"),
        offset_source=hash_file(folder/"LABEL_POSITION_AUDIT.json"),results=out,wall_seconds=None,
        scope="Deterministic standardized score addition across all offered numeric options. MMLU source weights selected on paid first-short readouts; ARC uses its stronger native early-stop readout, so acquisition contexts differ. ARC is development. Nonzero weights charge both contexts in full; weight zero buys native only. All registered weights reported separately from source selection. End-to-end wall time unmeasured."))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
