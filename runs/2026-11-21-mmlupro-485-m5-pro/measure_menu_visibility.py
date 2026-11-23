"""Paired physical test: derive a numerical answer before seeing the multiple-choice menu."""
from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import portable_voc
from collect_sciq_word_reviews import bind, register
from measure_stream_review import ROOT, STUDY, batches
from mmlupro_blind_fusion_live import readout, scorer_for
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer
from voc_baseline.inference import derived_seed

CAP = 96
TASK = "\n\nDerive the requested numerical answer. Start directly with the relevant facts or calculation and give a short justification."


def arm(backend,items,seed,hidden):
    requests=[]
    start=perf_counter()
    for q,_ in items:
        question=q["question"]
        stem=question.rsplit(" Answer choices are ",1)[0]
        prompt=backend.prepare_control((stem if hidden else question)+TASK)
        requests.append((prompt,CAP,derived_seed(seed,q["id"],"short-derivation"),False))
    drafts=backend.generate_many(requests)
    rows=[]
    for (q,_),req,d in zip(items,requests,drafts,strict=True):
        question=q["question"]; vals=options(question)
        context=backend.prepare_control(question+"\n\nWorking:\n"+d.text)+backend.encode("Final answer: "+r"\boxed{")
        ro=readout(backend,scorer_for(backend),context,[backend.encode(v+"}") for v in vals],vals)
        rows.append(dict(id=q["id"],seed=seed,kept=d.token_ids,draft=d.text,finish=d.finish_reason,seed_used=req[2],
                         submitted=len(req[0]),readout=ro,gen=len(d.token_ids)+ro["generated"],
                         total=len(d.token_ids)+ro["generated"]+ro["submitted"]+len(req[0])))
    return dict(rows=rows,seconds=perf_counter()-start)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    _,qmodel,plan,_=bind(root)
    out=root/ROOT/STUDY/"menu-visibility";out.mkdir(exist_ok=True)
    bank={};refs={}
    for name,(panel,qs,controls,_,h) in batches(root,"source"):
        refs[name]=h
        for q,c in zip(qs,controls,strict=True):
            assert q["id"]==c["problem_id"]
            bank.setdefault(panel,{}).setdefault(q["id"],{})[int(c["seed"])]=(q,c)
    ids={p:sorted(group,key=lambda k:sha256(("visibility-v1/"+k).encode()).digest())[:16 if p=="MMLU" else 8] for p,group in bank.items()}
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),original=refs,ids=ids,q=qmodel.sha256,
         seeds=[103303,103307],cap=CAP,primary="hidden",scope="Hash-select 16 MMLU and all 8 SciQ-pilot author training items. Full original question restored before identical single numerical readout in both arms. Exact seed matched by problem; order balanced by batch and seed. Compare hidden/visible and historical Original70 with full input+generation. Expand only if hidden beats visible and Original70 at both seeds pooled, at most half Original70 generation per seed and no increase in submitted+generated. Paper holdout never accessed."))
    backend=None;hashes={};by_group={};paired={}
    for panel,keys in ids.items():
        for offset in range(0,len(keys),8):
            for j,seed in enumerate((103303,103307)):
                items=[bank[panel][k][seed] for k in keys[offset:offset+8]]
                name=f"{panel}-{offset:03d}-{seed}.json";p=out/name
                order=["visible","hidden"] if (j+offset//8)%2==0 else ["hidden","visible"]
                if not p.exists():
                    if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                    outputs={a:arm(backend,items,seed,a=="hidden") for a in order}
                    atomic(p,dict(registration=reg,order=order,arms=outputs))
                raw=read(p);assert raw["registration"]==reg and raw["order"]==order
                hashes[name]=hash_file(p)
                d=by_group.setdefault(panel,{}).setdefault(str(seed),{k:Counter() for k in ("original","visible","hidden")})
                cross=paired.setdefault(panel,{}).setdefault(str(seed),Counter())
                for i,(q,c) in enumerate(items):
                    grade=lambda t:int(grade_answer(t,q["answer"],q["grader"]).correct)
                    h=grade((c["raw"].get("answer") or {}).get("text",""));assert h==int(c["correct"])
                    d["original"].update(n=1,hits=h,gen=c["output_tokens"],total=c["output_tokens"]+c["input_tokens_submitted"])
                    choices=[];hits=[]
                    for a in ("visible","hidden"):
                        z=raw["arms"][a]["rows"][i];assert z["id"]==q["id"] and z["seed"]==seed
                        idx=z["readout"]["choice"];hit=grade(r"\boxed{"+options(q["question"])[idx]+"}")
                        assert z["gen"]==len(z["kept"])+z["readout"]["generated"] and z["total"]==z["gen"]+z["submitted"]+z["readout"]["submitted"]
                        d[a].update(n=1,hits=hit,gen=z["gen"],total=z["total"])
                        choices.append(idx);hits.append(hit)
                    cross.update(changed=int(choices[0]!=choices[1]),fix=int(hits[1]>hits[0]),spoil=int(hits[0]>hits[1]))
                for a in ("visible","hidden"):d[a]["seconds"]+=raw["arms"][a]["seconds"]
    pooled={s:{a:sum((p[s][a] for p in by_group.values()),Counter()) for a in ("original","visible","hidden")} for s in ("103303","103307")}
    eligible=all(v["hidden"]["hits"]>max(v["visible"]["hits"],v["original"]["hits"]) and
                 v["hidden"]["gen"]*2<=v["original"]["gen"] and v["hidden"]["total"]<=v["original"]["total"] for v in pooled.values())
    atomic(out/"AUDIT.json",dict(registration=reg,receipts=hashes,training_only=True,independent=False,by_group=by_group,paired=paired,
          pooled=pooled,eligible=eligible,scope="seconds are complete candidate batch windows after model loading. Original70 per-subset wall unavailable because subsampling changes physical batches."))
    print(pooled,eligible,flush=True)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
