"""Measure one arithmetic calculation, paired with and without native working notes."""
from fractions import Fraction
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
import freeze_abstention_budget as train
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program
from voc_baseline.inference import derived_seed

PROMPT = ("Give one arithmetic expression that computes the requested value. "
          "Use numbers, parentheses, and arithmetic operators. Do not write the result or an explanation.\n\n"
          "Example: From 3 bags of 8 beads remove 9. How many remain?\nanswer = 3 * 8 - 9\n\n")


def study_dir(root):
    return root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/paired-training256"


def accepted(text,finish,values):
    lines=text.splitlines()
    expr=lines[0].strip() if lines else ""
    # An incomplete expression can coincidentally evaluate to an offered distractor.
    if not expr or (finish!="eos" and "\n" not in text):return None,expr
    audit=evaluate_program("answer = "+expr)
    if audit["valid"] and audit["operations"] and Fraction(audit["answer"]) in values:
        return values.index(Fraction(audit["answer"])),expr
    return None,expr


def run(root):
    parent=study_dir(root);out=parent/"calculation";out.mkdir(exist_ok=True)
    proto=read(parent/"REGISTRATION.json");audit=read(parent/"AUDIT.json")
    ids=sorted(proto["training"],key=lambda k:sha256(("paired-calc/v1/"+k).encode()).digest())
    seeds=proto["seeds"]
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),source=hash_file(parent/"AUDIT.json"),
        parser=hash_file(Path(evaluate_program.__code__.co_filename)),ids=ids,seeds=seeds,cap=48,
        scope="Paired question-only vs question plus real native draft on these 256 training items. Both use one arithmetic expression, no displayed menu in request; native draft may mention choices. Exact bounded evaluation; require a complete first line with an operation and an exact offered value. Keep rejected generations. Two variants: pay both literal read and calculation then adopt any accepted calculation, or do calculation first and skip literal read when accepted. Pilot first 64 by hash; extend to all only when either method's override corrects more than it spoils in BOTH seeds. Always report conditional wins/losses and full expenses. 128 reserved and 105 formal excluded."))
    labels={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    states={};literal={}
    for j,s in enumerate(seeds):
        for i in range(0,256,8):
            f=parent/f"{i//8:02d}-{s}.json";assert hash_file(f)==audit["receipts"][f.name]
            literal.update({(k,s):v for k,v in read(f)["rows"].items()})
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        f=Path(name);assert hash_file(f)==h;d=read(f)
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k in labels:
                states[k,d["seed"]]=(o if c["route"] in ("projected","two_projected") else c)["original_state"]
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;receipts={};results={}
    for off in range(0,len(ids),8):
        keys=ids[off:off+8]
        for j,s in enumerate(seeds):
            kinds=("question","draft") if (off//8+j)%2==0 else ("draft","question")
            for kind in kinds:
                f=out/f"{off//8:02d}-{s}-{kind}.json"
                if not f.exists():
                    if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                    req=[];tick=perf_counter()
                    for k in keys:
                        q=labels[k]["question"].rsplit(" Answer choices are ",1)[0]
                        text=PROMPT+"Problem: "+q
                        if kind=="draft":
                            notes=b.tokenizer.decode(states[k,s]["reasoning"],skip_special_tokens=True)
                            text+="\n\nPartial working notes (may be incorrect):\n"+notes
                        ctx=b.prepare_control(text)+b.encode("answer = ")
                        req.append((ctx,48,derived_seed(s,k,"short-exact-calculation"),False))
                    generated=b.generate_many(req);measured=perf_counter()-tick;rows={}
                    for k,request,ans in zip(keys,req,generated,strict=True):
                        opts=labels[k]["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                        take,expr=accepted(ans.text,ans.finish_reason,list(map(Fraction,opts)))
                        emit=0 if take is None else len(b.encode(r"\boxed{"+opts[take]+"}"))
                        rows[k]=dict(ids=ans.token_ids,text=ans.text,finish=ans.finish_reason,submitted=len(request[0]),
                                     choice=take,expr=expr,emit=emit)
                    atomic(f,dict(registration=seal,rows=rows,generation_seconds=measured))
                d=read(f);assert d["registration"]==seal and set(d["rows"])==set(keys);receipts[f.name]=hash_file(f)
                entry=results.setdefault(str(s),{}).setdefault(kind,dict(rows=[],seconds=0.))
                entry["seconds"]+=d["generation_seconds"]
                for k,row in d["rows"].items():
                    q=labels[k];st=states[k,s];old=literal[k,s];take=row["choice"]
                    opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    assert accepted(row["text"],row["finish"],list(map(Fraction,opts)))[0]==take
                    hit=old["stop"][0] if take is None else int(Fraction(opts[take])==Fraction(q["answer"]))
                    assert int(Fraction(opts[old["readout"]["choice"]])==Fraction(q["answer"]))==old["stop"][0]
                    g=len(row["ids"])+row["emit"];t=g+row["submitted"]
                    paid=[hit,old["stop"][1]+g,old["stop"][2]+t]
                    first=paid.copy()
                    if take is not None:
                        first=[hit,g,t]
                        if kind=="draft":
                            first[1]+=len(st["reasoning"]);first[2]+=len(st["reasoning"])+len(st["prompt"])
                    entry["rows"].append(dict(id=k,accepted=take is not None,stop=old["stop"],original=old["original"],
                        paid=paid,first=first,hit_delta=hit-old["stop"][0]))
        if off==56:
            advance=any(all(sum(x["hit_delta"] for x in results[str(s)][kind]["rows"])>0 for s in seeds) for kind in ("draft","question"))
            atomic(out/"PILOT.json",dict(registration=seal,extend=advance,counts={s:{k:sum(x["hit_delta"] for x in v["rows"]) for k,v in vv.items()} for s,vv in results.items()}))
            if not advance:break
    for bykind in results.values():
        for v in bykind.values():
            rows=v["rows"];v.update(n=len(rows),accepted=sum(x["accepted"] for x in rows),
                wins=sum(x["hit_delta"]>0 for x in rows),losses=sum(x["hit_delta"]<0 for x in rows),
                totals={a:np.sum([x[a] for x in rows],axis=0).tolist() for a in ("paid","first","original","stop")})
    atomic(out/"AUDIT.json",dict(registration=seal,by_seed=results,receipts=receipts,independent=False))
    print({s:{k:(v["n"],v["accepted"],v["wins"],v["losses"],v["totals"]["first"]) for k,v in a.items()} for s,a in results.items()})


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
