"""Delete the worked example and repeat the identical source questions and sampling seeds."""
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register
from measure_prefix_calculation import PROMPT,accepted,study_dir
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.arithmetic_program import evaluate_program
from voc_baseline.inference import derived_seed


def run(root):
    parent=study_dir(root);src=parent/"calculation";out=src/"without-example";out.mkdir(exist_ok=True)
    au=read(src/"AUDIT.json");reg=read(src/"REGISTRATION.json");ids=reg["ids"][:64];seeds=reg["seeds"]
    prompt=PROMPT.split("Example:",1)[0]
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),prior=hash_file(src/"AUDIT.json"),
        prompt=prompt,ids=ids,seeds=seeds,scope="Paired prompt ablation, same 64 pilot questions and seeded requests. Delete only the demonstration. Report strict completed nontrivial calculations and separately all exact on-menu numeric commitments including constants. Compute actual delta over prior literal stop and charge both actions; sample exposed, no new model or formal test."))
    gold={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines()) if q["id"] in ids}
    native={}
    for file,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        p=Path(file);assert hash_file(p)==h;d=read(p)
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k in gold:native[k,d["seed"]]=(o if c["route"] in ("projected","two_projected") else c)["original_state"]
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);b=None;receipts={};res={}
    for file,h in au["receipts"].items():
        old=src/file;assert hash_file(old)==h
        off,seed,arm=old.stem.split("-");kind=arm;s=int(seed);keys=ids[8*int(off):8*(int(off)+1)];dest=out/file
        oldrows=read(old)["rows"]
        if not dest.exists():
            if b is None:b,_,_=v60.gate.backend_for(REG,plan)
            tick=perf_counter();req=[]
            for k in keys:
                question=gold[k]["question"].rsplit(" Answer choices are ",1)[0];text=prompt+"Problem: "+question
                if kind=="draft":text+="\n\nPartial working notes (may be incorrect):\n"+b.tokenizer.decode(native[k,s]["reasoning"],skip_special_tokens=True)
                ctx=b.prepare_control(text)+b.encode("answer = ");req.append((ctx,48,derived_seed(s,k,"short-exact-calculation"),False))
            ans=b.generate_many(req);seconds=perf_counter()-tick
            atomic(dest,dict(registration=seal,seconds=seconds,rows={k:dict(text=a.text,ids=a.token_ids,finish=a.finish_reason,
                    submitted=len(request[0])) for k,a,request in zip(keys,ans,req,strict=True)}))
        d=read(dest);assert d["registration"]==seal;receipts[file]=hash_file(dest)
        stop={r["id"]:r["stop"] for r in au["by_seed"][seed][kind]["rows"]}
        for label,rows in (("example",oldrows),("without",d["rows"])):
            for k in keys:
                z=rows[k];q=gold[k];opts=q["question"].rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ");vals=list(map(Fraction,opts))
                strict,expr=accepted(z["text"],z["finish"],vals);decision=evaluate_program("answer = "+expr)
                val=Fraction(decision["answer"]) if decision["valid"] and (z["finish"]=="eos" or "\n" in z["text"]) else None
                for mode,idx in (("strict",strict),("allow_constant",vals.index(val) if val in vals else None)):
                    hit=stop[k][0] if idx is None else int(vals[idx]==Fraction(q["answer"]))
                    if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                    emit=0 if idx is None else len(b.encode(r"\boxed{"+opts[idx]+"}"))
                    g=len(z["ids"])+emit
                    r=res.setdefault(seed,{}).setdefault(kind,{}).setdefault(label,{}).setdefault(mode,dict(n=0,adopted=0,wins=0,losses=0,correct=0,copy=0,generated=0,total=0))
                    r["n"]+=1;r["adopted"]+=int(idx is not None);r["wins"]+=int(hit>stop[k][0]);r["losses"]+=int(hit<stop[k][0])
                    r["correct"]+=hit;r["copy"]+=int(expr.replace(" ","")=="3*8-9")
                    r["generated"]+=stop[k][1]+g;r["total"]+=stop[k][2]+g+z["submitted"]
    atomic(out/"AUDIT.json",dict(registration=seal,receipts=receipts,results=res,independent=False))
    print({s:{k:d["without"] for k,d in a.items()} for s,a in res.items()})


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
