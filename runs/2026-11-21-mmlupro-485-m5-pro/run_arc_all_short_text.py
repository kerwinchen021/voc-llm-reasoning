"""Run the same calibrated short action on every exposed ARC question, bypassing MMLU allocation."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import fcntl
import json
import sys
import numpy as np
import portable_voc
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_compact_short_text_policy import cheap
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    p=root/"short-option-rotation-development/mmlu-transfer";compact=p/"compact-live";out=p/"arc-all-short";out.mkdir(exist_ok=True)
    primary=read(compact/"AUDIT.json");prior=checked_batch(compact/"REGISTRATION.json",primary["registration"])
    q,plan,_,_,binding=inputs(root,portable_voc.MODEL.parent);assert q.sha256==prior["q"] and binding["files"]==prior["model"]
    w=np.array(prior["weights"]);reg=out/"REGISTRATION.json"
    seal=dict(runner=hash_file(Path(__file__)),policy=hash_file(Path(cheap.__code__.co_filename)),
        model=prior["model"],q=q.sha256,weights=prior["weights"],parent=hash_file(compact/"AUDIT.json"),
        batches={group:v for group,v in prior["plan"].items() if group.startswith("ARC")},
        scope="Development-only all-short counterfactual; after seeing which routes MMLU allocation actually selected, evaluate the previously frozen compact 112-token action on every ARC author training question in its original batch and both seeds. Entire route timed. Compare whole-batch Original70 and compact entry allocation.")
    if reg.exists():assert read(reg)==seal
    else:atomic(reg,seal)
    b=None;receipts={};stats={};pairs={}
    arc=root/"arc-author-train-numeric-development";src=read(arc/"AUDIT.json")["panels"]
    ref=root/"arc-short-vote-development/batches"
    # The short-action forecast uses only previously metered MMLU fit halves.
    rate=read(compact/"VERIFIED.json")["training_route_gen"]["blind_112"]
    for group,v in seal["batches"].items():
        roster=arc/src[group]["file"];assert hash_file(roster)==v["roster"]
        qs={d["id"]:d for d in map(json.loads,roster.read_text().splitlines())}
        for n,h in sorted(v["files"].items()):
            base=checked_batch(ref/n,h);keys=base["ids"];seed=base["seed"];c=base["arms"]["original70"]
            para=checked_batch(compact/(group+"-"+n),primary["receipts"][group+"-"+n]);file=out/n
            if not file.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                t=perf_counter();batch=[(Problem(k,qs[k]["question"],qs[k]["answer"],qs[k]["grader"]),seed) for k in keys]
                rows,ledger=cheap(b,v60,batch,w)
                atomic(file,dict(registration=hash_file(reg),base=h,rows=rows,ledger=ledger,seconds=perf_counter()-t))
            receipt=read(file);assert receipt["registration"]==hash_file(reg) and receipt["base"]==h
            s=stats.setdefault(f"{group}/{seed}",Counter())
            for k,orig in zip(keys,c["rows"],strict=True):
                subject=qs[k];r=receipt["rows"][k];assert k==orig["problem_id"] and orig["seed"]==seed
                grade=lambda ans:int(grade_answer(ans,subject["answer"],subject["grader"]).correct)
                hit=grade(r["answer"]);oh=grade((orig["raw"].get("answer") or {}).get("text",""));assert oh==orig["correct"]
                ch=grade(para["rows"][k]["answer"])
                assert r["gen"]==r["short"]["draft_generated"]+r["short"]["generated"]+len(r["reads"])+r["emit"]
                assert r["sub"]==r["short"]["draft_submitted"]+r["short"]["submitted"]+sum(d["submitted"] for d in r["reads"])
                s.update(n=1,correct=hit,original=oh,compact=ch,compact_short=int(para["rows"][k]["action"]=="blind_112"),fix=int(hit>oh),spoil=int(hit<oh))
                pairs[f"{k}/{seed}"]=dict(panel=group,correct=hit,original=oh,compact=ch,gen=r["gen"],total=r["gen"]+r["sub"])
            ld=receipt["ledger"]
            assert ld["gen"]==sum(r["gen"] for r in receipt["rows"].values()) and ld["sub"]==sum(r["sub"] for r in receipt["rows"].values())
            s.update(generated=ld["gen"],total=ld["gen"]+ld["sub"],forecast_error_sum=abs(len(keys)*rate-ld["gen"]),
                original_gen=c["generated"],original_total=c["submitted"]+c["generated"],seconds=receipt["seconds"],original_seconds=c["seconds"])
            receipts[n]=hash_file(file);print(n,flush=True)
    for label,s in stats.items():
        group,seed=label.split("/");d=np.array([v["correct"]-v["original"] for k,v in pairs.items() if k.endswith("/"+seed) and v["panel"]==group])
        rng=np.random.default_rng(1021)
        s.update(gen_saving_pct=100*(1-s["generated"]/s["original_gen"]),total_saving_pct=100*(1-s["total"]/s["original_total"]),
                 batch_gen_wape_pct=100*s["forecast_error_sum"]/s["generated"])
        s["paired_delta_95_pp"]=(100*np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1),[.025,.975])).tolist()
        s["meets_accuracy_and_gen"]=1000*(s["correct"]-s["original"])>=s["n"] and 2*s["generated"]<=s["original_gen"]
    atomic(out/"AUDIT.json",dict(independent=False,registration=hash_file(reg),receipts=receipts,by_seed=stats,paired=pairs))


if __name__=="__main__":
    r=Path(sys.argv[1]).resolve()
    with (r/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(r)
