"""Independently reconcile the actual selected branches with their itemized request bills."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from stage_range_training import ROOT
from voc_baseline.grading import grade_answer


def bill(row):
    arm=row["action"];r=row["raw"]
    if arm==3:
        s=r["short"];ds=r["reads"]
        return (s["draft_generated"]+s["generated"]+sum(d["generated"] for d in ds)+r["emit"],
                s["draft_submitted"]+s["submitted"]+sum(d["submitted"] for d in ds),r["choice"])
    if arm==0:
        n=r["native"];state=n["state"];ro=n["readout"]
        extra=0;prefix=0;choice=r["i"]
    else:
        state=r["initial"];ro=r["readout"];choice=r["choice"]
        extra=int(r["forced"])+len(r["suffix"])
        assert extra<=(16 if arm==1 else 64)
        prefix=(len(state["reasoning"])+len(state["prompt"]))*int(r["forced"])
        assert prefix==r["resubmitted"]
    return (len(state["reasoning"])+extra+ro["generated"]+sum(d["generated"] for d in r["entry"]),
            len(state["prompt"])+prefix+ro["submitted"]+sum(d["submitted"] for d in r["entry"]),choice)


def run(root):
    stage=root/ROOT/"range-training-mixed";live=stage/"live";word=root/ROOT/"sciq/word-numbers"
    report=read(live/"VERIFIED.json")
    previous=read(word/"entry-q-live/VERIFIED.json")
    all_panels=panels(root,word)
    stats=defaultdict(lambda:defaultdict(Counter))
    for name,h in report["receipts"].items():
        s=Path(name).stem.split("-")[-1];panel,qs,old,_,_=all_panels[name]
        rows=checked_batch(live/name,h)["rows"]
        prior=checked_batch(word/"entry-q-live"/name,previous["receipts"][name])["rows"]
        detail={r["id"]:r for r in report["details"][panel][s]}
        tally=stats[panel][s]
        for q,c in zip(qs,old,strict=True):
            k=q["id"];r=rows[k];g,sub,choice=bill(r)
            text=r"\boxed{"+options(q["question"])[choice]+"}"
            assert text==r["text"] and g==r["gen"] and g+sub==r["total"]
            def hit(t):
                return int(grade_answer(t,q["answer"],q["grader"]).correct)
            base=hit((c["raw"].get("answer") or {}).get("text",""))
            new=hit(text);earlier=hit(prior[k]["text"])
            assert [base,new,c["output_tokens"],g,c["input_tokens_submitted"]+c["output_tokens"],g+sub]==[
                detail[k][v] for v in ("baseline_hit","hit","baseline_gen","gen","baseline_total","total")]
            tally.update(rows=1,gen=g,total=g+sub,changed_action=int(r["action"]!=prior[k]["action"]),
                         correct_now=new,correct_before=earlier,fixed_vs_control=int(new>base),lost_vs_control=int(new<base))
    assert sum(t["rows"] for panels_ in stats.values() for t in panels_.values())==112
    for panel,ss in stats.items():
        for s,t in ss.items():
            c=report["by_panel"][panel][s]
            assert (t["gen"],t["total"],t["changed_action"],t["correct_now"])==(c["gen"],c["total"],c["changed"],c["hits"])
    atomic(stage/"BILLS_VERIFIED.json",dict(source=hash_file(live/"VERIFIED.json"),runner=hash_file(Path(__file__)),by_panel=stats,
           scope="All 112 outputs rebuilt from chosen index, graded with matched control, billed from the recorded requests including repeated prefixes and short-path final emission."))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
