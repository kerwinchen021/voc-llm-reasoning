"""Regrade all three measured arms and predict delayed-final token use from training only."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from collect_sciq_word_reviews import roster
from measure_native_resume import training_inputs
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer


def run(root):
    src=root/"short-option-rotation-development/mmlu-transfer/science-training/sciq";folder=src/"word-numbers"
    res=folder/"resume64";out=folder/"deferred-final"
    dev=read(folder/"development/VERIFIED.json");au=read(out/"AUDIT.json");ma=read(res/"AUDIT.json")
    source=defaultdict(list)
    for name,dig,es in training_inputs(src,folder):
        ext=checked_batch(res/name,ma["receipts"][name])
        assert dig==ext["source"]
        for e in es:
            n=e["native"];gen=e["gen"];total=e["total"]
            if n["forced"]:
                a=ext["rows"][n["id"]];ro=n["readout"]
                gen+=a["extra"]-ro["generated"]
                total+=a["extra_total"]-ro["generated"]-ro["submitted"]
            source[n["seed"]].append([gen,total])
    bank={q["id"]:q for q in roster(folder,"development")}
    cases=defaultdict(dict);wall=defaultdict(Counter)
    for name,h in au["receipts"].items():
        block=checked_batch(out/name,h);control=checked_batch(folder/"development"/name,dev["receipts"][name])
        s=control["seed"];wall[s]["delayed"]+=block["seconds"]
        wall[s]["early"]+=control["arms"]["candidate"]["wall"];wall[s]["original"]+=control["arms"]["original"]["wall"]
        for d,e,o in zip(block["rows"],control["arms"]["candidate"]["rows"],control["arms"]["original"]["rows"],strict=True):
            k=d["id"];q=bank[k];assert k==e["id"]==o["problem_id"] and d["seed"]==e["seed"]==s
            def hit(t):return int(grade_answer(t,q["answer"],q["grader"]).correct)
            old=hit((o["raw"].get("answer") or {}).get("text",""))
            early=hit(e["policy"]["text"]);delayed=hit(d["text"])
            assert options(q["question"])[d["choice"]]==d["text"][7:-1]
            gen=len(d["initial"]["reasoning"])+int(d["forced"])+len(d["suffix"])+d["readout"]["generated"]+sum(x["generated"] for x in d["entry"])
            sub=len(d["initial"]["prompt"])*(1+int(d["forced"]))+len(d["initial"]["reasoning"])*int(d["forced"])+d["readout"]["submitted"]+sum(x["submitted"] for x in d["entry"])
            assert (gen,sub,gen+sub)==(d["gen"],d["submitted"],d["total"])
            assert [old,early,delayed]==[dev["details"][str(s)]["original"][k]["correct"], dev["details"][str(s)]["candidate"][k]["correct"],au["paired"][str(s)][k]["correct"]]
            assert k not in cases[s]
            cases[s][k]=[old,early,delayed,gen,gen+sub]
    report={}
    for s,records in cases.items():
        m=np.array(list(records.values()))
        assert m.shape==(26,5) and len(source[s])==138
        sums=m.sum(axis=0);ref=au["by_seed"][str(s)]
        assert sums.tolist()==[ref["original"]["correct"],ref["early"]["correct"],ref["correct"],ref["gen"],ref["total"]]
        pred=np.mean(source[s],axis=0);wape=100*np.abs(m[:,3:]-pred).sum(axis=0)/sums[3:]
        report[s]=dict(fixed_vs_early=int(np.sum(m[:,2]>m[:,1])),spoiled_vs_early=int(np.sum(m[:,2]<m[:,1])),
            fixed_vs_original=int(np.sum(m[:,2]>m[:,0])),spoiled_vs_original=int(np.sum(m[:,2]<m[:,0])),
            training_only_forecast_mean=pred.tolist(),forecast_wape_pct=wape.tolist(),actual_three_arm_wall=wall[s],
            accuracy_delta_pp=ref["delta_pp"],generated_saving_pct=ref["gen_saving_pct"],total_saving_pct=ref["total_saving_pct"],
            interval=ref["paired95"],passes_dev=ref["passes_dev"])
    atomic(out/"VERIFIED.json",dict(independent=False,runner=hash_file(Path(__file__)),audit=hash_file(out/"AUDIT.json"),
        training_receipts=hash_file(res/"AUDIT.json"),n_regraded=156,by_seed=report,
        scope="Regraded all three arms from original answers and recomputed delayed cost from raw prompt, prefix, suffix and readouts. Token cost forecast is mean delayed-final cost derived using 138 source questions per seed; this retrospective forecasting diagnostic does not use development outcomes in fitting. Times for the delayed arm were measured in a later session."))
    print(report)


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
