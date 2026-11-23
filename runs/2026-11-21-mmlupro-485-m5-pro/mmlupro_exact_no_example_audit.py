"""Audit the matched removal of the numerical example in the calculator prompt."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from mathbench_route_development import prefix_features
from mathbench_transfer_fit import features
from mmlupro_bounded_correction import proposal
from mmlupro_draft_action_audit import draft_features, stage_replay
from mmlupro_exact_correction import verify
from mmlupro_exact_correction_audit import failure_detail
from mmlupro_route_confirmation import REG, SEEDS, options
from mmlupro_uncapped_judge_audit import incumbent
from mmlupro_v60_submitted_audit import audit_v60, read
import portable_voc
from voc_baseline.grading import numeric_value


MODES=("with_example","without_example")


def condition(trial,base,tokenizer):
    if trial is None:
        return base
    proof=trial["proof"]
    emission=len(tokenizer.encode(r"\boxed{"+proof["choice"]+"}",add_special_tokens=False).ids) if proof else 0
    return (trial["correct"] if proof else base[0],base[1]+trial["generated"]+emission,base[2]+trial["submitted"])


def run(root):
    baseline,primary,resume,original,variant=(root/name for name in (
        "mmlupro-477-route-confirmation","mmlupro-477-full-batch-development",
        "mmlupro-draft-actions-development","mmlupro-exact-correction-development", "mmlupro-exact-no-example-development"))
    files=[p/n for p,n in ((baseline,"AUDIT.json"),(primary,"AUDIT.json"),(resume,"ACQUISITION.json"),
                          (original,"ACQUISITION.json"),(variant,"ACQUISITION.json"))]
    a,b,c,d,e=map(read,files)
    assert read(variant/"manifest.json")["status"]=="complete"
    assert e["registration"]["primary"]==portable_voc.hash_file(files[1])
    assert e["registration"]["runner"]==portable_voc.hash_file(Path(__file__).with_name("mmlupro_exact_no_example.py"))
    assert e["registration"]["parser"]==d["registration"]["runner"]==portable_voc.hash_file(Path(verify.__code__.co_filename))
    assert all(e["registration"][k]==d["registration"][k] for k in ("model","q","cap","temperature"))
    tokenizer=Tokenizer.from_file(str(portable_voc.MODEL.with_name("tokenizer.json")))
    cohort={q["id"]:q for q in map(json.loads,REG.with_name("cohort477.jsonl").read_text().splitlines())}
    submitted=audit_v60(root)
    entered=[]
    folds=[]
    seeds=[]
    vectors=[]
    records=[]
    seen={}
    count=defaultdict(lambda: defaultdict(Counter))
    pairing=defaultdict(Counter)
    seconds=defaultdict(Counter)
    for name,checksum in sorted(e["batches"].items()):
        sources=[p/"batches"/name for p in (baseline,primary,resume,original,variant)]
        assert list(map(portable_voc.hash_file,sources))==[
            a["verified_batches"][name],b["batch_hashes"][name],c["batches"][name],d["batches"][name],checksum]
        old,fast,extended,examples,plain=map(read,sources)
        ids,seed=fast["ids"],fast["seed"]
        assert all((v["ids"],v["seed"])==(ids,seed) for v in (old,extended,examples,plain))
        seconds[seed]["with_example"]+=examples["arms"]["decompose"][1]
        seconds[seed]["without_example"]+=plain["seconds"]
        fold=sha256(("draft-action-v1|"+name.split("-",1)[0]).encode()).digest()[0]%5
        for i,(qid,control,draft) in enumerate(zip(ids,old["arms"]["original70"]["rows"],fast["rows"],strict=True)):
            assert (qid,seed)==(draft["id"],draft["seed"])==(control["problem_id"],control["seed"])
            assert (qid,seed) not in seen and seen.get((qid,next(s for s in SEEDS if s!=seed)),fold)==fold
            seen[qid,seed]=fold
            question=cohort[qid]["question"]
            offers=options(question)
            values=[float(numeric_value(x)) for x in offers]
            chosen=proposal(draft["accepted"],offers)
            raw=proposal((draft["answer"] or {}).get("text",""),offers)
            readout=draft.get("late_readout") or {}
            vectors.append(np.r_[features(cohort[qid]),draft_features(draft,values),prefix_features(draft,values),
                                 bool(readout),readout.get("margin",0.),chosen is not None,raw is not None,
                                 raw is not None and chosen==raw])
            seeds.append(seed)
            folds.append(fold)
            base=incumbent(draft,extended["arms"]["resume"][0][i],submitted[name][i])
            x,y=examples["arms"]["decompose"][0][i],plain["rows"][i]
            assert (x is None)==(y is None)
            entered.append((control["correct"],control["output_tokens"],control["output_tokens"]+control["input_tokens_submitted"]))
            entered_results=[condition(trial,base,tokenizer) for trial in (x,y)]
            records.append((base,*entered_results))
            if x is None:
                continue
            pairing[seed]["attempts"]+=1
            pairing[seed]["accepted_without_only"]+=not x["proof"] and bool(y["proof"])
            pairing[seed]["accepted_with_only"]+=bool(x["proof"]) and not y["proof"]
            pairing[seed]["accepted_both"]+=bool(x["proof"]) and bool(y["proof"])
            pairing[seed]["correctness_net_without_minus_with"]+=entered_results[1][0]-entered_results[0][0]
            for mode,trial,result in zip(MODES,(x,y),entered_results,strict=True):
                p=count[mode][seed]
                # Mark matches to the original demonstration literals even in the no-example condition.
                p[failure_detail(question,trial,"decompose")]+=1
                p.update(accepted=int(trial["proof"] is not None),accepted_correct=int(trial["correct"]==1),
                         gains=int(result[0]>base[0]),losses=int(result[0]<base[0]),
                         submitted=trial["submitted"],generated=trial["generated"])
    assert len(seen)==954 and set(folds)==set(range(5))
    labels=("continue_if_capped",*MODES)
    matrix=np.array(records)
    # A request was made on both branches whenever either branch cost exceeds the base.
    eligible=matrix[:,1,1]>matrix[:,0,1]
    assert np.array_equal(eligible,matrix[:,2,1]>matrix[:,0,1])
    assert int(eligible.sum())==e["attempts"]==d["attempts"]["decompose"]
    replay=stage_replay(labels,{"pre_correction":np.array(vectors)},*matrix.transpose(2,0,1),
        np.c_[np.ones(len(eligible),dtype=bool),eligible,eligible],np.array(entered),np.array(folds),np.array(seeds))
    report=dict(registration=e["registration"],runner_sha256=portable_voc.hash_file(Path(__file__)),
        source_digests={str(p.relative_to(root)):portable_voc.hash_file(p) for p in files},states=len(seen),
        batches=len(e["batches"]),by_condition=count,paired=pairing,component_seconds=seconds,results=replay,
        scope="Paired development measurement. Both conditions use the same per-question sampling seed and numeric verifier. "
        "Elapsed component time for the two executions was measured in separate windows. The held-batch route pays every "
        "attempt; the whole policy was replayed and has no measured end-to-end latency.")
    output=variant/"AUDIT.json"
    tmp=output.with_suffix(".next")
    tmp.write_text(json.dumps(report,indent=2)+"\n")
    tmp.replace(output)
    print("Verified",len(seen),"states and",int(eligible.sum()),"matched prompt pairs.")


if __name__=="__main__":
    run(Path(sys.argv[1]))
