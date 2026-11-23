"""Paired true-, absent-, and unrelated-draft readouts on a frozen legacy prefix sample."""
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

import freeze_abstention_budget as train
import portable_voc
from collect_sciq_word_reviews import bind,register
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import MODEL,hash_file
from probe_rotated_short_options import block_logits
from stochastic_voc import mathqa_validation_extension_online as legacy
from voc_baseline.data import Problem


def draws(b,q,values,notes):
    letters="ABCDE"
    ids=[b.encode(" "+letter) for letter in letters]
    assert all(len(t)==1 for t in ids)
    cases=[]
    for shift in (0,1):
        order=[(j+shift)%5 for j in range(5)]
        menu="\n".join(f"{c}. {values[j]}" for c,j in zip(letters,order,strict=True))
        text=train.stem(q)
        if notes:text+="\n\nDraft notes (may contain errors):\n"+notes
        text+="\n\nSelect the correct answer. Respond with its letter only.\n"+menu
        cases.append((b.prepare_control(text)+b.encode("Answer:"),[v[0] for v in ids],order))
    rows=[]
    for (prompt,_,order),v in zip(cases,block_logits(b,cases),strict=True):
        rows.append(dict(order=order,logits=v.tolist(),submitted=len(prompt),generated=1))
    return rows


def run(root):
    study=root/train.ROOT/train.REL/"common-menu/program-check/prospective-budget32/archive896"
    out=study/"draft64";out.mkdir(exist_ok=True)
    source=legacy.OUTPUT/"AUDIT.json";archive=read(source)
    cohort=legacy.ROOT/"cohort896.jsonl"
    import json
    bank={q["id"]:q for q in map(json.loads,cohort.read_text().splitlines())}
    versions={};native={}
    for filename,h in archive["batch_hashes"].items():
        p=Path(filename);assert hash_file(p)==h
        d=read(p);seed=d["seed"]
        for k,ref,c in zip(d["ids"],d["arms"]["original70"]["rows"],d["arms"]["candidate"]["rows"],strict=True):
            if c["route"] in ("existing","expanded"):continue
            versions.setdefault(k,set()).add(seed)
            r=ref if c["route"] in ("projected","two_projected") else c
            native[k,seed]=(r["original_state"],r,ref)
    assert len(versions)==654 and all(v==set(legacy.SEEDS) for v in versions.values())
    ids=sorted(versions,key=lambda k:sha256(("archive-draft-control64/"+k).encode()).digest())[:64]
    tokenizer=Tokenizer.from_file(str(MODEL.with_name("tokenizer.json")))
    donors={}
    for seed in legacy.SEEDS:
        for k in ids:
            target=len(native[k,seed][0]["reasoning"])
            options=[v for v in ids if v!=k and train.program.source.exposure.signature(train.stem(bank[k]["question"]))!=train.program.source.exposure.signature(train.stem(bank[v]["question"]))]
            donors[k,seed]=min(options,key=lambda v:(abs(len(native[v,seed][0]["reasoning"])-target),sha256((k+"/"+v).encode()).digest()))
    seal=register(out/"REGISTRATION.json",dict(code=hash_file(Path(__file__)),block=hash_file(Path(block_logits.__code__.co_filename)),
        study=hash_file(source),cohort=hash_file(cohort),prior=hash_file(study/"QACTION.json"),ids=ids,seeds=list(legacy.SEEDS),
        donors={str(s):{k:donors[k,s] for k in ids} for s in legacy.SEEDS},
        scope="64 hash-selected questions among 654 exposed historical fallbacks. Compare same two rotated five-letter reads with the true observed native draft, no draft, and a hash-tiebroken nearest-length draft from another question. Blinded prompts, matched exact menu and readout; classify by mean centered aligned logits. Charge actual submitted inputs, two scoring tokens, canonical emission and initial native state only when a draft is used. Wrong-draft is a diagnostic control using the recipient native state's acquisition bill; no end-to-end wall assertion. Record elapsed readout time separately, shared question-level paired bootstrap."))
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,_,plan,_=bind(root);backend=None;receipts={}
    byseed={}
    for j,seed in enumerate(legacy.SEEDS):
        totals={kind:[] for kind in ("none","true","unrelated","fallback","original")};timing={}
        for off in range(0,len(ids),8):
            batch=ids[off:off+8];f=out/f"{off//8}-{seed}.json"
            if not f.exists():
                if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                raw={};wall={}
                kinds=("none","true","unrelated");shift=(off//8+j)%3
                for kind in kinds[shift:]+kinds[:shift]:
                    tick=perf_counter();items={}
                    for k in batch:
                        q=bank[k]["question"];opts=q.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                        target=native[k,seed][0]["reasoning"]
                        donor=donors[k,seed]
                        draft=target if kind=="true" else native[donor,seed][0]["reasoning"][:len(target)] if kind=="unrelated" else []
                        notes=tokenizer.decode(draft,skip_special_tokens=True)
                        items[k]=dict(draws=draws(backend,q,opts,notes),draft_length=len(draft))
                    wall[kind]=perf_counter()-tick;raw[kind]=items
                atomic(f,dict(registration=seal,rows=raw,read_seconds=wall))
            raw=read(f);receipts[f.name]=hash_file(f);assert raw["registration"]==seal
            for kind,t in raw["read_seconds"].items():timing[kind]=timing.get(kind,0)+t
            for k in batch:
                row=bank[k];q=row["question"];problem=Problem(k,q,row["answer"],row["grader"])
                opts=q.rsplit(" Answer choices are ",1)[1].removesuffix(". Give the numerical value.").split(", ")
                state,fall,orig=native[k,seed]
                for kind in ("none","true","unrelated"):
                    evidence=raw["rows"][kind][k]["draws"]
                    combined=np.mean([np.array(d["logits"])[np.argsort(d["order"])] for d in evidence],axis=0)
                    ans=r"\boxed{"+opts[int(combined.argmax())]+"}"
                    gen=sum(d["generated"] for d in evidence)+len(tokenizer.encode(ans,add_special_tokens=False).ids)
                    inp=sum(d["submitted"] for d in evidence)
                    if kind!="none":gen+=len(state["reasoning"]);inp+=len(state["prompt"])
                    totals[kind].append([int(legacy.prior.short.score(problem,ans)),gen,gen+inp])
                for key,r in (("original",orig),("fallback",fall)):
                    hit,g=legacy.regrade(r,problem)
                    totals[key].append([hit,g])
            print(f.name,flush=True)
        a,none,wrong=(np.array(totals[k])[:,0] for k in ("true","none","unrelated"))
        ix=np.random.default_rng(5167).integers(64,size=(20000,64))
        byseed[str(seed)]=dict(totals={k:np.sum(v,axis=0).tolist() for k,v in totals.items()},read_seconds=timing,
           correct_vs_none=[int((a>none).sum()),int((a<none).sum())],
           true_minus_control_pp95={k:np.quantile(100*(a-v)[ix].mean(axis=1),[.025,.975]).tolist() for k,v in (("none",none),("unrelated",wrong))})
    atomic(out/"AUDIT.json",dict(registration=seal,n=64,by_seed=byseed,receipts=receipts,independent=False))
    print(byseed)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(root)
