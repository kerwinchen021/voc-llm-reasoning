"""Score the literal five numerical completions at observed equation-draft checkpoints."""
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
import freeze_abstention_budget as train
from audit_range_fallback import solve
from collect_sciq_word_reviews import bind,register
from measure_native_budget_split import CUE
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stochastic_voc import mathqa_validation_extension_online as legacy
from stochastic_voc.mathqa_extension_submitted_tokens import native_input
from stochastic_voc.mathqa_finalization_cue_development import SUFFIXES
from voc_baseline.data import Problem
from voc_baseline.inference import Generation


def run(root):
    src=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896/draft64"
    out=src/"literal";out.mkdir(exist_ok=True);proto=read(src/"REGISTRATION.json")
    ids=proto["ids"];seeds=proto["seeds"];caps=(0,32,96)
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),numeric=hash_file(src/"numeric/AUDIT.json"),
        scorer=hash_file(Path(readout.__code__.co_filename)),caps=list(caps),
        scope="64 exposed archived questions. Score all literal candidate numeric strings plus closing brace, using the established length-normalized likelihood scorer. Pay the native prefix, retained equation generation and its submitted context when used, and all readout work at each checkpoint. Each hypothetical path pays its own single readout, separately timed. No future tokens or labels in readout. Ground-truth grading and shared selection oracle only after score acquisition; no end-to-end timing."))
    bank={q["id"]:q for q in map(json.loads,(legacy.ROOT/"cohort896.jsonl").read_text().splitlines())}
    states={};receipts={};ref=np.zeros((2,64,3),int);actions={cap:ref.copy() for cap in caps}
    for name,h in read(legacy.OUTPUT/"AUDIT.json")["batch_hashes"].items():
        path=Path(name);assert hash_file(path)==h
        d=read(path)
        for k,c,o in zip(d["ids"],d["arms"]["candidate"]["rows"],d["arms"]["original70"]["rows"],strict=True):
            if k in ids:states[k,d["seed"]]=((o if c["route"] in ("projected","two_projected") else c)["original_state"],o)
    from stochastic_voc import evidence_restart as v60
    portable_voc.bridge();_,_,plan,_=bind(root)
    b=None; timings={}
    for j,s in enumerate(seeds):
        timings[str(s)]={cap:0. for cap in caps}
        for off in range(0,64,8):
            keys=ids[off:off+8];dest=out/f"{off//8}-{s}.json";nf=src/"numeric"/dest.name
            assert hash_file(nf)==read(src/"numeric/AUDIT.json")["receipts"][nf.name]
            native=read(nf)["rows"]
            if not dest.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                rows={};wall={}
                for cap in caps:
                    finals={};tick=perf_counter()
                    for k in keys:
                        q=bank[k]["question"];opts=q.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                        st=states[k,s][0];initial=st["reasoning"]
                        ctx=st["prompt"]+initial+b.finalization_suffix(Generation([],"",st["finish_reason"],0.))
                        kept=native[k]["ids"][:cap] if cap else []
                        if cap:
                            ctx+=b.encode(SUFFIXES["equation_cue"]);assert len(ctx)==native[k]["submitted"]
                        r=readout(b,scorer_for(b),ctx+kept+b.encode(CUE),[b.encode(v+"}") for v in opts],opts)
                        g=len(initial)+len(kept)+r["generated"]
                        finals[k]=dict(readout=r,generated=g,total=g+len(st["prompt"])+(len(ctx) if cap else 0)+r["submitted"])
                    wall[str(cap)]=perf_counter()-tick;rows[str(cap)]=finals
                atomic(dest,dict(registration=seal,rows=rows,readout_seconds=wall))
            d=read(dest);assert d["registration"]==seal
            receipts[dest.name]=hash_file(dest)
            for cap in caps:
                timings[str(s)][cap]+=d["readout_seconds"][str(cap)]
                for i,k in enumerate(keys,off):
                    q=bank[k];p=Problem(k,q["question"],q["answer"],q["grader"]);r=states[k,s][1]
                    hit,g=legacy.regrade(r,p);ref[j,i]=[hit,g,g+native_input(r)]
                    z=d["rows"][str(cap)][k];opts=p.question.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                    output=r"\boxed{"+opts[z["readout"]["choice"]]+"}"
                    actions[cap][j,i]=[int(legacy.prior.short.score(p,output)),z["generated"],z["total"]]
    base=ref.sum(axis=1);report={cap:dict(totals=a.sum(axis=1).tolist(),oracle=solve(a,ref,base,base[:,0]+1)) for cap,a in actions.items()}
    atomic(out/"AUDIT.json",dict(registration=seal,seeds=seeds,receipts=receipts,original=base.tolist(),
        by_cap=report,readout_seconds=timings,independent=False))
    print(report)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
