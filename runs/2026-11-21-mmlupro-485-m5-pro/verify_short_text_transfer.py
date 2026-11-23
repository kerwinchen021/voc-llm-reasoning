"""Reconcile calibrated fusion decisions, full costs and matched live timing on development."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from tokenizers import Tokenizer

from calibrate_short_text_fusion import prepare,picks
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def run(root):
    p=root/"short-option-rotation-development/mmlu-transfer";cal=read(p/"SHORT_TEXT_CALIBRATION.json")
    a,f=prepare(root);rate=Counter();cnt=Counter();w=np.array(cal["weights"])
    for group in ("fit_old","fit_fresh"):
        for r,i in zip(a[group],picks(a[group],w)):
            rate["blind_112"]+=r["gen"]+r["emit"][i];cnt["blind_112"]+=1
        for r in f[group]:
            label=r["key"].rsplit("/",1)[1];rate[label]+=r["baseline"][1];cnt[label]+=len(r["ids"])
    rates={k:float(v/cnt[k]) for k,v in rate.items()}
    vocab=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    expensive=read(p/"FUSION_VERIFIED.json");receipts=read(p/"AUDIT.json")["receipts"]
    short=read(p/"short-costs/AUDIT.json")["rows"];snips={}
    for n,h in read(p/"retrieved/AUDIT.json")["receipts"].items():snips.update(checked_batch(p/"retrieved"/n,h)["records"])
    sample=read(p/"short-text-live/AUDIT.json");out={};bybatch={};cases={}
    for panel,d in zip(("old","fresh"),PANELS):
        src=root/d;qs={r["id"]:r for r in map(json.loads,(src/"cohort.jsonl").read_text().splitlines())}
        for name,h in read(p/"REGISTRATION.json")["batches"][panel].items():
            ref=checked_batch(src/"metal/batches"/name,h)
            n=panel+"/"+name;entry={r["id"]:r["entry"] for r in checked_batch(p/n,receipts[n])["rows"]}
            b=ref["arms"].get("fusion112") or ref["arms"]["direct_box_fallback"]["base"];bill=Counter()
            expected=0.;seed=ref["seed"]
            for path,v in b["policy_paths"].items():
                if path!="blind_112":bill.update(gen=v["generated"],total=v["submitted"]+v["generated"])
            for r in b["rows"]:
                k=r["id"];key=f"{k}/{seed}";path=r["executed_path"];ans=r["answer"];expected+=rates[path]
                if path=="blind_112":
                    i=cal["result"]["choices"][key];value=options(qs[k]["question"])[i];ans=r"\boxed{"+value+"}"
                    emit=len(vocab.encode(value+"}",add_special_tokens=False).ids)
                    ds=entry[k][:2]+snips[k]["draws"];assert len(ds)==4
                    _,g,t=short[key]["short"]
                    bill.update(gen=g+sum(x["generated"] for x in ds)+emit,total=t+sum(x["generated"]+x["submitted"] for x in ds)+emit)
                h1=int(grade_answer(ans,qs[k]["answer"],qs[k]["grader"]).correct)
                cc=expensive["cases"][key];assert cc["batch"]==name and cc["panel"]==panel
                cases[key]=dict(correct=h1,original=cc["original"],batch=n,panel=panel)
                bill.update(n=1,correct=h1,original=cc["original"])
            ctrl=ref["arms"]["original70"];bybatch[n]=dict(bill,forecast=expected,original_gen=ctrl["generated"],original_total=ctrl["generated"]+ctrl["submitted"])
            if panel+"-"+name in sample["receipts"]:
                live=sample["by_seed"][f"{panel}/{seed}"];bybatch[n].update(live_gen_delta=live["generated"]-bill["gen"],
                    live_total_delta=live["total"]-bill["total"],live_correct_delta=live["correct"]-bill["correct"])
        for seed in (103303,103307):
            label=f"{panel}/{seed}"
            rows=[v for k,v in bybatch.items() if k.startswith(panel+"/") and k.endswith(f"-{seed}.json")]
            deltas=[v["correct"]-v["original"] for k,v in cases.items() if k.endswith(f"/{seed}") and v["panel"]==panel];assert len(deltas)==48 and len(rows)==6
            summary={t:sum(v[t] for v in rows) for t in ("n","correct","gen","total","original","original_gen","original_total")}
            target=cal["result"]["by_seed"]["complement_"+label];assert all(target[k]==v for k,v in summary.items())
            ci=np.quantile(np.array(deltas)[np.random.default_rng(1021).integers(48,size=(10000,48))].mean(axis=1),[.025,.975])*100
            summary.update(fix=deltas.count(1),spoil=deltas.count(-1),paired_delta_95_pp=ci.tolist(),
                gen_saving_pct=100*(1-summary["gen"]/summary["original_gen"]),total_saving_pct=100*(1-summary["total"]/summary["original_total"]),
                batch_gen_wape_pct=100*sum(abs(v["forecast"]-v["gen"]) for v in rows)/summary["gen"])
            out[label]=summary
    sources=["SHORT_TEXT_CALIBRATION.json","FUSION_VERIFIED.json","short-text-live/AUDIT.json","retrieved/AUDIT.json","short-costs/AUDIT.json","AUDIT.json"]
    atomic(p/"SHORT_TEXT_VERIFIED.json",dict(independent=False,runner=hash_file(Path(__file__)),sources={n:hash_file(p/n) for n in sources},
        by_seed=out,paired=cases,batches=bybatch,live=sample["by_seed"],training_route_cost=rates,
        scope="Independent numerical regrade of all 192 development outcomes; combine physical short, excerpt and entry costs plus emitted numbers on short paths and the recorded exact non-short subgroup bills. One paired batch per group for wall. Paired bootstrap over questions, WAPE on six archived batch bills per cell."))
    print(out)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
