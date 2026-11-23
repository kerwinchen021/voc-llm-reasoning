"""Check bank separation and independently reconstruct both live policies' request ledgers."""
from pathlib import Path
import sys
from measure_stream_review import ROOT,STUDY,batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from reserve_fresh_numeric_panels import SOURCE
from stage_range_training import lines
from stage_sciq_numeric_training import stem
from voc_baseline.grading import grade_answer


def overlap(root):
    grams={}
    for role in ("source","transfer"):
        bank={}
        for _,(_,qs,_,_,_) in batches(root,role):
            for q in qs:bank[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
        grams[role]=bank
    hold=root/"mmlu-blind-fusion-holdout-protocol"
    protected={}
    for item in read(hold/"PROTOCOL.json")["panels"].values():
        p=hold/item["file"];assert hash_file(p)==item["prompts_sha256"]
        for q in lines(p):protected[q["id"]]=SOURCE.overlap.trigrams(stem(q["question"]))
    assert len(protected)==105
    output={}
    for name,bank in [("exposed_transfer",grams["transfer"]),("reserved_prompt_only",protected)]:
        near=SOURCE.overlap.nearest(grams["source"],bank)
        exact_ids=sorted(set(bank)&set(grams["source"]))
        flags={k:v for k,v in near.items() if v[1]>=SOURCE.overlap.CUTOFF}
        output[name]=dict(source=len(grams["source"]),other=len(bank),exact_ids=exact_ids,
                          threshold=SOURCE.overlap.CUTOFF,flagged=flags,highest=max(v[1] for v in near.values()))
    return output


def audit(root,folder):
    study=root/ROOT/STUDY;live=study/folder;r=read(live/"VERIFIED.json")
    controls=read(study/"live/VERIFIED.json");totals=[0,0,0];indices={}
    for batch,(group,qs,_,_,_) in batches(root,"transfer"):
        if group=="MMLU":continue
        seed=Path(batch).stem.split("-")[-1]
        if (group,seed) not in indices:indices[group,seed]={s["id"]:s for s in r["rows"][group][seed]}
        checked=checked_batch(live/batch,r["receipts"][batch])
        ctrl=checked_batch(study/"live"/batch,controls["receipts"][batch])["arms"]["control"]["rows"]
        for i,(v,orig) in enumerate(zip(qs,ctrl,strict=True)):
            k=v["id"];assert orig["problem_id"]==k
            data=checked["arms"]["q"]["rows"][k] if folder=="live" else checked["rows"][i]
            submitted=data["prompt"];gen=data["sampled"];assert gen==len(data["tokens"])+data["lookahead"]
            for obs in (data["early"],data["late"]):
                if obs:
                    assert len(obs["draws"])==2
                    submitted+=sum(d["submitted"] for d in obs["draws"]);gen+=sum(d["generated"] for d in obs["draws"])
            if data["action"]==2:
                if folder=="live":
                    retry=data["original_retry"];gen+=retry["output_tokens"];submitted+=retry["input_tokens_submitted"];raw=retry["raw"]
                else:
                    raw=data["tail"];gen+=raw["cost"]["generated_tokens"];submitted+=raw["cost"]["input_tokens_submitted"]
                text=(raw.get("answer") or {}).get("text","")
            else:
                end=data["late"] or data["early"];gen+=end["emit"];text=r"\boxed{"+options(v["question"])[end["choice"]]+"}"
            assert gen==data["gen"] and gen+submitted==data["total"] and text==data["text"]
            item=indices[group,seed][k]
            assert (int(grade_answer(text,v["answer"],v["grader"]).correct),gen,gen+submitted)==(item["hit"],item["g"],item["t"])
            totals[0]+=1;totals[1]+=gen;totals[2]+=submitted
    assert totals[0]==112
    return dict(n=totals[0],generated=totals[1],submitted=totals[2],source=hash_file(live/"VERIFIED.json"))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve();p=root/ROOT/STUDY
    if sys.argv[2]=="split":
        o=overlap(root);atomic(p/"SPLITS.json",o);print(o)
    else:
        result=audit(root,sys.argv[2]);atomic(p/sys.argv[2]/"BILLS.json",result);print(result)
