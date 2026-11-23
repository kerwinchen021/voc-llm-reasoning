"""Regrade the complementary panels and check cost forecasts and live sample differences."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from tokenizers import Tokenizer

from fuse_short_entry_answers import prepare_fusion
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
import portable_voc
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def run(root):
    folder=root/"short-option-rotation-development/mmlu-transfer"
    report=read(folder/"PAID_SHORT_FUSION.json");selected=report["outcomes"][report["chosen"]]
    early=read(folder/"AUDIT.json")["paired"];short=read(folder/"short-costs/AUDIT.json")["rows"]
    raw=read(folder/"ENTRY_PATH_PORTFOLIO.json")["ledger"]
    native=read(folder/"REGISTRATION.json")["batches"];probe={}
    for n,h in read(folder/"retrieved/AUDIT.json")["receipts"].items():probe.update(checked_batch(folder/"retrieved"/n,h)["records"])
    vocab=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    fitted=read(folder.parent/"live-smoke/MODEL.json")["training_ids"]
    a,f=prepare_fusion(root);train=Counter();count=Counter()
    for group in ("fit_old","fit_fresh"):
        for r in a[group]:
            i=r["X"][:,:4].sum(axis=1).argmax()
            train["blind_112"]+=r["gen"]+r["emit"][i];count["blind_112"]+=1
        for r in f[group]:
            path=r["key"].rsplit("/",1)[1];train[path]+=r["baseline"][1];count[path]+=len(r["ids"])
    rates={k:float(train[k]/count[k]) for k in count}
    livepath=folder/"fusion-live/AUDIT.json";live=read(livepath);cases={};results={};batches={}
    for panel,src in zip(("old","fresh"),PANELS):
        folder0=root/src;subjects={r["id"]:r for r in map(json.loads,(folder0/"cohort.jsonl").read_text().splitlines())}
        for name,h in native[panel].items():
            d=checked_batch(folder0/"metal/batches"/name,h);seed=d["seed"];ctrl=d["arms"]["original70"]
            p=d["arms"].get("fusion112") or d["arms"]["direct_box_fallback"]["base"]
            s=Counter();estimate=0
            for r,c in zip(p["rows"],ctrl["rows"],strict=True):
                k=r["id"];assert k==c["problem_id"] and k not in fitted;q=subjects[k]
                path=r["executed_path"];answer=r["answer"];estimate+=rates[path]
                if path=="blind_112":
                    ks=f"{k}/{seed}";i=selected["choices"][ks];v=options(q["question"])[i]
                    emit=len(vocab.encode(v+"}",add_special_tokens=False).ids)
                    ds=probe[k]["draws"];e=early[ks];ss=short[ks]["short"]
                    s.update(gen=e[2]+ss[1]+sum(row["generated"] for row in ds)+emit,
                             total=e[3]+ss[2]+sum(row["generated"]+row["submitted"] for row in ds)+emit)
                    answer=r"\boxed{"+v+"}"
                hit=int(grade_answer(answer,q["answer"],q["grader"]).correct)
                ref=int(grade_answer((c["raw"].get("answer") or {}).get("text",""),q["answer"],q["grader"]).correct)
                assert ref==c["correct"]
                cases[f"{k}/{seed}"]=dict(panel=panel,batch=name,hit=hit,original=ref)
                s.update(n=1,correct=hit,original=ref)
            for path,b in p["policy_paths"].items():
                if path!="blind_112":s.update(gen=b["generated"],total=b["generated"]+b["submitted"])
            s.update(original_gen=ctrl["generated"],original_total=ctrl["submitted"]+ctrl["generated"])
            bkey=panel+"/"+name;batches[bkey]=dict(s,forecast_gen=estimate)
            if panel+"-"+name in live["receipts"]:
                lr=live["by_seed"][f"{panel}/{seed}"]
                batches[bkey].update(live_generated_difference=lr["gen"]-s["gen"],
                    live_total_difference=lr["total"]-s["total"],live_correct_difference=lr["correct"]-s["correct"])
        for seed in (103303,103307):
            bs=[v for n,v in batches.items() if n.startswith(panel+"/") and n.endswith(f"-{seed}.json")]
            ds=[v["hit"]-v["original"] for k,v in cases.items() if k.endswith(f"/{seed}") and v["panel"]==panel]
            assert len(bs)==6 and len(ds)==48
            z={k:sum(v[k] for v in bs) for k in ("n","correct","gen","total","original","original_gen","original_total")}
            wanted=selected["by_seed"][f"complement_{panel}/{seed}"];assert all(z[k]==wanted[k] for k in z)
            rng=np.random.default_rng(1021);ci=np.quantile(np.array(ds)[rng.integers(48,size=(10000,48))].mean(axis=1),[.025,.975])*100
            z.update(fix=ds.count(1),spoil=ds.count(-1),paired_delta_95_pp=ci.tolist(),
                     gen_saving_pct=100*(1-z["gen"]/z["original_gen"]),total_saving_pct=100*(1-z["total"]/z["original_total"]),
                     batch_gen_wape_pct=100*sum(abs(v["forecast_gen"]-v["gen"]) for v in bs)/z["gen"])
            results[f"{panel}/{seed}"]=z
    files=["PAID_SHORT_FUSION.json","short-costs/AUDIT.json","ENTRY_PATH_PORTFOLIO.json","AUDIT.json","retrieved/AUDIT.json","fusion-live/AUDIT.json"]
    atomic(folder/"FUSION_VERIFIED.json",dict(independent=False,runner=hash_file(Path(__file__)),sources={p:hash_file(folder/p) for p in files},
        cases=cases,batches=batches,results=results,training_route_mean_generated=rates,live=live["by_seed"],
        scope="Independent regrade and resummation of 192 complementary development decisions. Forecast only uses means from the two fit halves by assigned route and prompt-only full-batch routing for test counts. WAPE on six batch sums per panel and seed. Paired percentile bootstrap over questions. Full real runtime only on one eight-question batch in each panel and seed."))
    print(results)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
