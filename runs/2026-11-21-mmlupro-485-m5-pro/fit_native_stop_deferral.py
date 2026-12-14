"""Estimate the value of deferring an early native stop, before buying any answer readout."""
from collections import Counter,defaultdict
import fcntl
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_original_replacement import original_rows
from combine_native_rotation_evidence import evidence
from fit_matched_native_rotation import bias_for
from learn_native_entry_disputes import pair,learn
from mmlupro_blind_fusion_live import readout,scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer
from voc_controller.state import State


def full_readout(backend,short,source):
    st=State.from_dict(source["original_state"])
    vals=options(st.question)
    ctx=short.complete_state_input(backend,st)+backend.encode("\n\nFinal answer: "+r"\boxed{")
    ro=readout(backend,scorer_for(backend),ctx,[backend.encode(v+"}") for v in vals],vals)
    return dict(id=source["problem_id"],seed=source["seed"],readout=ro,length=len(st.reasoning),
                gen=len(st.reasoning)+ro["generated"],sub=len(st.prompt)+ro["submitted"])


def acquire(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    f=root/"short-option-rotation-development";folder=f/"stop-deferral";folder.mkdir(exist_ok=True)
    e=read(f/"ENTRY_GATE.json");entries={}
    for rel,h in e["training_receipts"].items():entries.update(checked_batch(f/rel,h)["rows"])
    m=read(f/"MATCHED_NATIVE_TRANSFER.json");early={}
    for rel,h in m["receipts"].items():
        if rel.startswith("source-"):
            for n in checked_batch(f/"matched-prefixes"/rel,h)["rows"]:early[n["id"],n["seed"]]=n
    bank={}
    for panel,name in zip(("old","fresh"),PANELS,strict=True):
        for q in map(json.loads,(root/name/"cohort.jsonl").read_text().splitlines()):bank[q["id"]]=(q,panel)
    d=root/"arc-author-train-numeric-development";info=read(d/"AUDIT.json")["panels"]["ARC-Challenge"]
    assert hash_file(d/info["file"])==info["roster_sha256"]
    for q in map(json.loads,(d/info["file"]).read_text().splitlines()):bank[q["id"]]=(q,"ARC")
    live=read(f/"live-complete/AUDIT.json")
    for rel,h in live["receipts"].items():
        for r in checked_batch(f/rel,h)["rows"]:
            entries.setdefault(r["id"],r["entry"])
            early[r["id"],r["seed"]]=r["native"]
    controls,parents=original_rows(root)
    keys=sorted(early);assert len(keys)==238 and all(k in controls for k in keys)
    qm,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent)
    seal=dict(runner=hash_file(Path(__file__)),model=binding["files"],q=qm.sha256,
              sources=parents,early_source=hash_file(f/"MATCHED_NATIVE_TRANSFER.json"),entry=hash_file(f/"ENTRY_GATE.json"),
              live=hash_file(f/"live-complete/AUDIT.json"),keys=keys,
              design="Measure numeric suffix scores at recorded full Original70 reasoning checkpoint without its subsequent Q action. Finish with the same two positional entry reads and native dispute model as at early stop. Train early-vs-full choice only on MMLU. Only question-only entry scores and elapsed native length visible to deferral gate, before buying either numeric readout. Deferral runs to ordinary native stop or cap 256.")
    reg=folder/"REGISTRATION.json"
    if reg.exists():
        saved=read(reg);previous=root/"archived-run-sources/native_stop_deferral_acquisition_v1.py"
        if saved["runner"]!=seal["runner"]:
            assert saved["runner"]==hash_file(previous)
        assert dict(saved,runner=seal["runner"])==json.loads(json.dumps(seal))
    else:atomic(reg,seal)
    digest=hash_file(reg);backend=None;receipts={};groups=defaultdict(list)
    for i in range(0,len(keys),16):
        chunk=keys[i:i+16];path=folder/f"full-{i:03}.json"
        if not path.exists():
            if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
            start=perf_counter()
            measured=[full_readout(backend,v60.short,controls[k]) for k in chunk]
            atomic(path,dict(registration=digest,rows=measured,seconds=perf_counter()-start))
        b=read(path);assert b["registration"]==digest
        receipts[path.name]=hash_file(path)
        for key,late in zip(chunk,b["rows"],strict=True):
            k,s=key;assert key==(late["id"],late["seed"])
            q,group=bank[k];vals=options(q["question"]);ds=entries[k][:2];n=early[key];c=controls[key]
            target=np.array([int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct) for v in vals])
            groups[group].append(dict(id=k,seed=s,panel=group,target=target,draws=ds,early=n,late=late,
                cg=c["output_tokens"],ct=c["output_tokens"]+c["input_tokens_submitted"],original=int(c["correct"])))
    return groups,receipts,folder


def outcomes(head_source,held):
    bias=bias_for(head_source)
    def numbered(r,step):
        n=r[step]
        return pair(dict(r,ro=n["readout"],length=n["length"]),bias,"native")
    source=[numbered(r,"early") for r in head_source]
    vs=[]
    for stage in ("early","late"):
        rows=[numbered(r,stage) for r in held];prob,_=learn(source,rows)
        scores=[]
        for r,p in zip(rows,prob,strict=True):
            choice=r["entry"] if r["first"]!=r["entry"] and p>.5 else r["fused"]
            n=r[stage];g=n["gen"]+2;t=g+n["sub"]+sum(d["submitted"] for d in r["draws"][:2])
            scores.append([int(r["target"][choice]),g,t])
        vs.append(scores)
    values=np.stack(vs,axis=1)
    out=[]
    for r,v in zip(held,values,strict=True):
        z=evidence(r["draws"][:2],bias);order=np.sort(z);length=r["early"]["length"]
        x=np.array([order[-1]-order[-2],order[-1]-order[0],r["draws"][0]["choice"]==r["draws"][1]["choice"],
                    len(r["draws"][0]["order"]),r["draws"][0]["submitted"]/128,length/256,(length/256)**2])
        out.append(dict(r,x=x,v=v))
    return out


def train(train):
    # Fit both seed outcomes per question; one vote per question in the bootstrap.
    x=np.stack([r["x"] for r in train]);v=np.stack([r["v"][1,:2]-r["v"][0,:2] for r in train]).astype(float)
    v[:,1]/=1024;keys=np.array([r["id"] for r in train]);ids=np.unique(keys);heads=[]
    for j in range(5):
        freq=Counter(np.random.default_rng(7327+j).choice(ids,len(ids),replace=True));w=np.array([freq[k]/2 for k in keys])
        sc=StandardScaler().fit(x,sample_weight=w);m=Ridge(alpha=20.).fit(sc.transform(x),v,sample_weight=w)
        heads.append(dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=m.coef_.tolist(),intercept=m.intercept_.tolist()))
    return heads


def report(rows,heads,mode,price):
    result=defaultdict(Counter);ledger={}
    for r in rows:
        pred=np.mean([((r["x"]-h["mean"])/h["scale"])@np.array(h["coef"]).T+h["intercept"] for h in heads],axis=0)
        late=mode=="full" or (mode=="learned" and pred[0]>price*max(0.,pred[1]))
        h,g,t=map(int,r["v"][int(late)]);base=int(r["v"][0,0])
        s=result[f'{r["panel"]}/{r["seed"]}']
        s.update(n=1,correct=h,gen=g,total=t,original=r["original"],original_gen=r["cg"],original_total=r["ct"],
                 early=base,defer=int(late),fix=int(h>base),spoil=int(h<base))
        ledger[f'{r["id"]}/{r["seed"]}']=bool(late)
    return dict(stats=result,choices=ledger)


def run(root):
    groups,receipts,out=acquire(root)
    # Position offsets were originally calibrated on all four source permutations.
    # Only the first two orders are executed at deployment and enter the bill.
    f=out.parent
    for name,h in read(f/"ENTRY_GATE.json")["training_receipts"].items():
        records=checked_batch(f/name,h)["rows"]
        for group in ("old","fresh"):
            for r in groups[group]:
                if r["id"] in records:r["draws"]=records[r["id"]]
    old=outcomes(groups["fresh"],groups["old"]);fresh=outcomes(groups["old"],groups["fresh"])
    source=old+fresh;arc=outcomes(groups["old"]+groups["fresh"],groups["ARC"])
    verified=read(out.parent/"live-complete/VERIFIED.json")["by_seed"]
    h=train(source);checks=report(arc,h,"early",.5)
    for k,s in checks["stats"].items():
        ref=verified[k.split("/")[1]]
        assert [s[x] for x in ("correct","gen","total")]==[ref[x] for x in ("correct","gen","total")]
    results={}
    for label,tr,te in (("old",fresh,old),("fresh",old,fresh),("ARC",source,arc)):
        heads=train(tr);results[label]={mode:report(te,heads,mode,.5) for mode in ("early","full","learned")}
    atomic(out/"AUDIT.json",dict(independent=False,runner=hash_file(Path(__file__)),registration=hash_file(out/"REGISTRATION.json"),receipts=receipts,
        groups=results,heads=h,price=.5,wall_seconds=None,
        scope="Late readouts measured at archived Original70 checkpoints. Early ARC costs and decisions equal the complete physical candidate. Each replay selects exactly one native path and bills its two entry calls, native reasoning and final readout. Replay assumes the unforced suffix can continue from the same RNG state and batch scheduling. Requires whole-policy timing and live token-path checks. MMLU group swaps for source baseline labels; target ARC is outside training but already exposed."))
    print([(m,[(s['correct'],s['gen'],s['defer']) for s in v['stats'].values()]) for m,v in results["ARC"].items()])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
