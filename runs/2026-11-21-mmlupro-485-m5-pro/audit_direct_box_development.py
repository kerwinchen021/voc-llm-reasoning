"""Audit completed direct-box receipts against the local roster and branch ledgers."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_confirmation_audit import check_arm
from mmlupro_fresh_confirmation_audit import checked_receipt
from mmlupro_prompt_batch_independent_report import interval
from mmlupro_v60_submitted_audit import read
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
import portable_voc


def audit(study,output):
    from stochastic_voc.mmlupro_numeric_control_online import parent
    seal_file=study/"REGISTRATION.json";seal=read(seal_file)
    roster=study/"cohort.jsonl"
    assert portable_voc.hash_file(roster)==seal["roster_sha256"]
    ids=[row["id"] for row in map(json.loads,roster.read_text().splitlines())]
    records,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(roster)))
    bank={p.id:p for p in records}
    assert len(bank)==len(ids)==96 and set(ids)==set(bank)
    manifest=read(output/"manifest.json");binding=manifest["binding"]
    assert manifest["status"]=="complete" and not binding["old_smoke"]
    assert binding["registration"]==portable_voc.hash_file(seal_file)
    assert binding["runtime"]["original_q"]==seal["original"]
    assert binding["runtime"]["files"]["model.safetensors"]==seal["model"]
    assert set(manifest["receipts"])=={p.name for p in (output/"batches").glob("*.json")}
    summary=defaultdict(lambda:defaultdict(Counter));effects=defaultdict(Counter); groups=[]
    for i in range(0,len(ids),seal["batch_size"]):
        batch=ids[i:i+seal["batch_size"]];paired=[]
        for j,seed in enumerate(seal["seeds"]):
            ix=i//seal["batch_size"];name=f"{ix:03d}-{seed}.json"
            block=checked_receipt(output/"batches"/name,manifest["receipts"][name])
            order=seal["arms"][::1 if (ix+j)%2==0 else -1]
            assert (block["binding"],block["ids"],block["seed"],block["order"])==(binding,batch,seed,order)
            assert list(block["arms"])==order
            orig=block["arms"]["original70"];candidate=block["arms"]["direct_box_fallback"]
            base=candidate["base"];fallback=candidate["fallback"]
            ids_selected=[row["id"] for row in candidate["rows"] if row["original_fallback"]]
            if fallback:
                recovery={row["problem_id"]:row for row in fallback["rows"]}
                check_arm(fallback,ids_selected,seed,"original70",bank,parent.regrade)
                assert list(recovery)==ids_selected
                effects[seed].update(fallback_generated=fallback["generated"],fallback_submitted=fallback["submitted"],
                                     fallback_seconds=fallback["seconds"])
            else:
                recovery={}
                assert not ids_selected
            for field in ("generated","submitted"):
                assert base[field]==sum(row[field] for row in base["policy_paths"].values())
                assert candidate[field]==base[field]+(fallback[field] if fallback else 0)
            for key,live,initial in zip(batch,candidate["rows"],base["rows"],strict=True):
                assert live["id"]==initial["id"]==key and live["seed"]==initial["seed"]==seed
                if key in recovery:
                    assert live["entry_action"]=="blind_112" and live["first_answer"]==initial["answer"]
                    assert live["answer"]==(recovery[key]["raw"].get("answer") or {}).get("text","")
                else:assert live["answer"]==initial["answer"]
            arrays=[]
            for tag,arm in (("original70",orig),("direct_box_fallback",candidate),("before_fallback",base)):
                hits,cost,_,_=check_arm(arm,batch,seed,tag,bank,parent.regrade)
                summary[seed][tag].update(n=len(batch),correct=sum(hits),**cost)
                if tag!="before_fallback":
                    arrays.append([len(hits),sum(hits),cost["generated"],cost["submitted"],cost["generated"]+cost["submitted"],cost["seconds"]])
            for key,control,final,first in zip(batch,orig["rows"],candidate["rows"],base["rows"],strict=True):
                if key in recovery:
                    effects[seed].update(fallback_initial_correct=first["correct"],fallback_final_correct=final["correct"],
                                         fallback_reference_correct=control["correct"])
                if first["entry_action"]=="blind_112":
                    effects[seed].update(short_final_correct=final["correct"],short_reference_correct=control["correct"])
                effects[seed].update(improved=int(final["correct"]>control["correct"]),regressed=int(final["correct"]<control["correct"]),
                                     short_entries=int(first["entry_action"]=="blind_112"),fallbacks=int(key in recovery),
                                     branch_fixes=int(final["correct"]>first["correct"]),branch_losses=int(final["correct"]<first["correct"]))
            paired.append(arrays)
        groups.append(paired)
    assert len(manifest["receipts"])==manifest["target"]==len(groups)*len(seal["seeds"])
    ranges=interval([groups]);out={}
    for j,seed in enumerate(seal["seeds"]):
        ref=summary[seed]["original70"];new=summary[seed]["direct_box_fallback"]
        diff=new["correct"]-ref["correct"]
        assert diff==effects[seed]["improved"]-effects[seed]["regressed"]
        for arm in summary[seed].values():arm["total"]=arm["generated"]+arm["submitted"]
        out[seed]=dict(arms=summary[seed],transitions=effects[seed],delta_pp=100*diff/ref["n"],
            generated_saving_pct=100*(1-new["generated"]/ref["generated"]),total_saving_pct=100*(1-new["total"]/ref["total"]),
            wall_saving_pct=100*(1-new["seconds"]/ref["seconds"]),paired_95=ranges[j],
            passes=1000*diff>=ref["n"] and 2*new["generated"]<=ref["generated"])
    atomic(output/"RECONCILED.json",dict(independent=False,device=binding["device"],states=len(ids)*len(out),paired_outputs=2*len(ids)*len(out),
        registration_sha256=portable_voc.hash_file(seal_file),manifest_sha256=portable_voc.hash_file(output/"manifest.json"),
        receipt_hashes=manifest["receipts"],by_seed=out,pass_both_seeds=all(v["passes"] for v in out.values()),
        verifier_sha256=portable_voc.hash_file(Path(__file__)),
        scope="New development questions. Stratified order by physical batch; compare both complete policies including extra Original70 work and all repeated submitted prompts. Intervals resample paired batches with shared draws across seeds."))
    for seed,r in out.items():print(seed,{k:r[k] for k in ("delta_pp","generated_saving_pct","total_saving_pct","wall_saving_pct","passes")},r["transitions"])


if __name__=="__main__":audit(*(Path(x).resolve() for x in sys.argv[1:]))
