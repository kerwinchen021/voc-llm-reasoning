"""Physically run the frozen first-draft recourse rule and Original70 on matched fresh batches."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from arc_short_vote_development import draw_group
from fit_first_short_recourse import risk
from fit_sequential_short_vote import observe
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation import baseline
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def candidate(b,q,v60,pairs,policy):
    start=perf_counter()
    draws=draw_group(b,v60.short,pairs,0)
    features=np.asarray([observe(p.question,d) for (p,_),d in zip(pairs,draws,strict=True)])
    values=risk(policy,features)
    restart=[i for i,s in enumerate(values) if policy["threshold"] is not None and s>policy["threshold"]]
    fallback=baseline(b,q,v60,[pairs[i] for i in restart]) if restart else None
    originals={r["problem_id"]:r for r in fallback["rows"]} if fallback else {}
    rows=[]
    for i,((p,seed),d) in enumerate(zip(pairs,draws,strict=True)):
        f=originals.get(p.id)
        answer=(f["raw"].get("answer") or {}).get("text","") if f is not None else r"\boxed{"+d["value"]+"}"
        rows.append(dict(id=p.id,seed=seed,answer=answer,correct=int(v60.short.score(p,answer)),
                         draw=d,statistic=float(values[i]),action="original_restart" if f is not None else "accept_first"))
    return dict(rows=rows,generated=sum(d["gen"] for d in draws)+(fallback["generated"] if fallback else 0),
                submitted=sum(d["sub"] for d in draws)+(fallback["submitted"] if fallback else 0),
                fallback=fallback,seconds=perf_counter()-start)


def run(root,model):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.mmlupro_numeric_control_online import parent
    q,plan,_,_,binding=inputs(root,model)
    study=root/"first-short-transfer-development"
    freeze=study/"RECOURSE_FROZEN.json";policy=read(freeze)["model"]
    cohort=read(study/"REGISTRATION.json")
    ro=root/PANELS[1]/"cohort.jsonl"
    assert portable_voc.hash_file(ro)==cohort["sources"]["fresh"]["roster"]
    data,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(ro)))
    bank={p.id:p for p in data}
    out=study/"live";out.mkdir(exist_ok=True)
    reg=out/"REGISTRATION.json"
    design=dict(policy=portable_voc.hash_file(freeze),model=binding["files"],q=q.sha256,source=portable_voc.hash_file(study/"AUDIT.json"),
               runner=portable_voc.hash_file(Path(__file__)),rule="All four fresh source batches and both seeds. Re-run both complete policies in alternating order. Include Q fitting only offline; candidate timing includes feature extraction, model selection, first draft and any actual subbatch restarts.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    b,_,_=v60.gate.backend_for(REG,plan)
    warm=b.prepare_control("What is two plus two?")
    b.generate_many([(warm,16,109113,True)])
    sha=portable_voc.hash_file(reg);audit=read(study/"AUDIT.json")
    receipts={};summary={};all_ids=set()
    for j,key in enumerate(cohort["plans"]["fresh"]):
        for k,seed in enumerate(cohort["seeds"]):
            name=f"{key}-{seed}.json";src=checked_batch(study/"fresh"/name,audit["receipts"]["fresh"][name])
            ids=src["ids"];pairs=[(bank[i],seed) for i in ids]
            order=["original70","candidate"] if (j+k)%2==0 else ["candidate","original70"]
            file=out/name
            if not file.exists():
                arms={}
                for arm in order:
                    arms[arm]=baseline(b,q,v60,pairs) if arm=="original70" else candidate(b,q,v60,pairs,policy)
                atomic(file,dict(ids=ids,seed=seed,registration=sha,order=order,arms=arms))
            rec=read(file);assert (rec["ids"],rec["order"],rec["registration"],rec["seed"])==(ids,order,sha,seed)
            items=summary.setdefault(seed,{tag:Counter() for tag in ("original70","candidate","paired")})
            arms=rec["arms"];correct={}
            for arm in order:
                response=arms[arm]
                hits,charged,_,_=check_arm(response,ids,seed,arm,bank,parent.regrade)
                items[arm].update(n=len(ids),correct=sum(hits),generated=charged["generated"],total=charged["submitted"]+charged["generated"],seconds=charged["seconds"])
                correct[arm]=np.array(hits,dtype=int)
            cand=arms["candidate"];restart=[r["id"] for r in cand["rows"] if r["action"]=="original_restart"];fallback=cand["fallback"]
            assert bool(fallback)==bool(restart)
            if fallback:check_arm(fallback,restart,seed,"original70",bank,parent.regrade)
            for field,abbrev in (("generated","gen"),("submitted","sub")):
                assert cand[field]==sum(r["draw"][abbrev] for r in cand["rows"])+(fallback[field] if fallback else 0)
            for i,r,d in zip(ids,cand["rows"],src["draws"],strict=True):
                assert r["draw"]["id"]==d["id"]==i and (i,seed) not in all_ids
                all_ids.add((i,seed))
                feat=np.array([observe(bank[i].question,r["draw"])])
                value=float(risk(policy,feat)[0]);assert np.isclose(r["statistic"],value)
                assert (i in restart)==(policy["threshold"] is not None and value>policy["threshold"])
                items["paired"].update(first_draft_changed=int(r["draw"]["draft_ids"]!=d["draft_ids"]))
            delta=correct["candidate"]-correct["original70"]
            items["paired"].update(restarts=len(restart),fixes=int((delta>0).sum()),losses=int((delta<0).sum()))
            receipts[name]=portable_voc.hash_file(file)
            print(name,flush=True)
    assert len(all_ids)==64 and len(receipts)==8
    atomic(out/"AUDIT.json",dict(independent=False,by_seed=summary,receipts=receipts,registration=sha,
               scope="Fresh MMLU development subset, 32 questions, two seeds, eight matched warmed M5 Pro batches. Alternating arm order by batch and seed. Actual wall seconds exclude checkpoint loading and include policy decisions and model requests."))
    print(summary,flush=True)


if __name__=="__main__":run(*(Path(s).resolve() for s in sys.argv[1:]))
