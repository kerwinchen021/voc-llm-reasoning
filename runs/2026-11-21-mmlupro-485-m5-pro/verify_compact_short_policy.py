"""Reconcile packed execution, forecast costs, and bound remaining MMLU bills after pruning."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np
from calibrate_short_text_fusion import prepare,picks
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from voc_baseline.grading import grade_answer


def run(root):
    folder=root/"short-option-rotation-development/mmlu-transfer"
    base=read(folder/"SHORT_TEXT_VERIFIED.json");m=read(folder/"SHORT_TEXT_CALIBRATION.json");w=np.array(m["weights"])
    assert len(w)==6 and w[2]==0 and np.all(w[[0,1,3,4,5]]>0)
    capture=read(folder/"retrieved/AUDIT.json");slice_reads={}
    for name,h in capture["receipts"].items():
        for k,r in checked_batch(folder/"retrieved"/name,h)["records"].items():
            slice_reads[k]=sum(d["submitted"]+d["generated"] for d in r["draws"])
    short=read(folder/"short-costs/AUDIT.json")["rows"]
    a,f=prepare(root);train=Counter();count=Counter()
    for g in ("fit_old","fit_fresh"):
        for r,i in zip(a[g],picks(a[g],w),strict=True):
            train["blind_112"]+=r["gen"]+r["emit"][i]-2*int(r["x"][0]);count["blind_112"]+=1
        for r in f[g]:
            path=r["key"].rsplit("/",1)[1];train[path]+=r["baseline"][1];count[path]+=len(r["ids"])
    rates={k.removesuffix("_432_fusion") if k=="native_432_fusion" else k:float(train[k]/count[k]) for k in train}
    rates["native_512"]=rates.pop("native")
    extra_path=root/"mmlupro-first-pass-blind-485-development/AUDIT.json"
    aux=[v["blind_224"] for v in read(extra_path)["by_seed"].values()]
    assert "blind_224" not in rates
    rates["blind_224"]=sum(v["generated"] for v in aux)/sum(v["n"] for v in aux)
    projected={};panel_records={}
    for label,original in base["by_seed"].items():
        panel,seed=label.split("/");direct=[k for k,v in base["paired"].items() if k.endswith("/"+seed) and v["panel"]==panel and k in short and short[k]["direct"]]
        stats=dict(original)
        stats.pop("batch_gen_wape_pct")
        stats["omitted_letter_reads"]=len(direct)*2;stats["gen"]-=2*len(direct)
        stats["total"]-=sum(slice_reads[k.rsplit("/",1)[0]] for k in direct)
        stats["gen_saving_pct"]=100*(1-stats["gen"]/stats["original_gen"])
        stats["total_saving_pct"]=100*(1-stats["total"]/stats["original_total"])
        projected[label]=stats
    src=folder/"compact-live";audit=read(src/"AUDIT.json");reg=checked_batch(src/"REGISTRATION.json",audit["registration"])
    roster={g:root/name/"cohort.jsonl" for g,name in zip(("old","fresh"),PANELS)}
    arc=root/"arc-author-train-numeric-development";aa=read(arc/"AUDIT.json")
    for g in ("ARC-Challenge","ARC-Easy"):roster[g]=arc/aa["panels"][g]["file"]
    paired={};by_batch={}
    for group,ro in roster.items():
        assert hash_file(ro)==reg["plan"][group]["roster"]
        qs={q["id"]:q for q in map(json.loads,ro.read_text().splitlines())}
        for name,h in reg["plan"][group]["files"].items():
            k=group+"-"+name;r=checked_batch(src/k,audit["receipts"][k]);assert r["source"]==h
            for row in r["rows"].values():
                if row["action"]=="blind_112":
                    assert len(row["reads"])==(2 if row["short"]["scores"] is None else 4)
                    assert row["gen"]==row["short"]["draft_generated"]+row["short"]["generated"]+len(row["reads"])+row["emit"]
                    assert row["sub"]==row["short"]["submitted"]+row["short"]["draft_submitted"]+sum(d["submitted"] for d in row["reads"])
            totals=Counter()
            for action,v in r["ledger"].items():
                assert v["n"]==sum(item["action"]==action for item in r["rows"].values())
                if action=="blind_112":
                    assert [v["gen"],v["sub"]]==[sum(item[t] for item in r["rows"].values() if item["action"]==action) for t in ("gen","sub")]
                totals.update(gen=v["gen"],total=v["gen"]+v["sub"])
            seed=name.rsplit("-",1)[1][:-5];label=group+"/"+seed
            for key,row in r["rows"].items():
                q=qs[key];hit=int(grade_answer(row["answer"],q["answer"],q["grader"]).correct)
                evidence=audit["paired"][f"{key}/{seed}"];assert evidence["hit"]==hit
                paired[f"{key}/{seed}"]=[hit,evidence["original"]]
            pred=sum(rates[action]*v["n"] for action,v in r["ledger"].items()) if all(key in rates for key in r["ledger"]) else None
            by_batch[k]=dict(label=label,gen=totals["gen"],total=totals["total"],forecast=pred,
                seconds=r["seconds"],path_seconds={a:v["seconds"] for a,v in r["ledger"].items()})
        if group.startswith("ARC"):
            assert {k.rsplit("/",1)[0] for k in paired if k.startswith("arc:"+group+":")}==set(qs)
    for label,s in audit["by_seed"].items():
        bs=[v for v in by_batch.values() if v["label"]==label]
        assert sum(v["gen"] for v in bs)==s["generated"] and sum(v["total"] for v in bs)==s["total"]
        p=dict(s);p["gen_saving_pct"]=100*(1-s["generated"]/s["original_gen"]);p["total_saving_pct"]=100*(1-s["total"]/s["original_total"])
        p["batch_gen_wape_pct"]=(100*sum(abs(v["forecast"]-v["gen"]) for v in bs)/s["generated"]
            if all(v["forecast"] is not None for v in bs) else None)
        p["meets_accuracy_and_gen"]=1000*(s["correct"]-s["original"])>=s["n"] and 2*s["generated"]<=s["original_gen"]
        panel_records[label]=p
    atomic(src/"VERIFIED.json",dict(independent=False,runner=hash_file(Path(__file__)),source=hash_file(src/"AUDIT.json"),
        reference=hash_file(folder/"SHORT_TEXT_VERIFIED.json"),component=hash_file(folder/"short-costs/AUDIT.json"),
        measured=panel_records,mmlu_complement_projection=projected,training_route_gen=rates,blind_224_source=hash_file(extra_path),batches=by_batch,
        scope="Real full-policy results on all 30 ARC development questions and first paired batch on two MMLU rosters. MMLU four full 48-question results are the audited replay with exact zero-coefficient readout costs removed; only MMLU samples were rerun with compact grouping. Forecasts use route means from disjoint MMLU training halves; blind_224 has no fit-half observations and uses the historical 485-question mean. No formal reserve or second model evaluated."))
    print([(k,p["correct"],p["original"],p["generated"],p["total"],round(p["seconds"],2)) for k,p in panel_records.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
