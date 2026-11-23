"""Estimate label preferences without answers using complete rotations on MMLU questions."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_rotated_short_options import policy
from run_short_draft_repair import prepare
from voc_baseline.grading import grade_answer


def score(draws,bias,count):
    evidence = np.zeros(4)
    used = draws[:count]
    for r in used:
        x = np.array(r["logits"])
        evidence[r["order"]] += x-x.mean()-bias
    return int(evidence.argmax()),sum(r["generated"] for r in used),sum(r["submitted"] for r in used)


def run(root):
    folder=root/"short-option-rotation-development"
    src=read(folder/"ENTRY_GATE.json")
    regs=checked_batch(folder/"TRAIN_REGISTRATION.json",src["registration"])
    logits={}
    for path,h in src["training_receipts"].items():
        b=checked_batch(folder/path,h)
        assert b["registration"]==src["registration"]
        for k,draws in b["rows"].items():
            assert k not in logits and len(draws)==4
            x=np.array([d["logits"] for d in draws])
            logits[k]=(x-x.mean(axis=1,keepdims=True)).mean(axis=0)
    assert set(logits)==set(regs["ids"]) and len(logits)==96
    bias=np.mean(list(logits.values()),axis=0)
    arc=prepare(root)[0]["ARC-Challenge"]
    p=root/"first-short-repair-development"
    parent=read(p/"AUDIT.json")
    expected=read(folder/"AUDIT.json")
    totals=defaultdict(Counter)
    deltas=defaultdict(list)
    for filename,h in expected["receipts"].items():
        batch=checked_batch(folder/filename,h)
        repair=checked_batch(p/"ARC-Challenge"/filename,parent["receipts"]["ARC-Challenge"][filename])
        for (q,d,c),s,rr in zip(arc[filename],batch["rows"],repair["rows"],strict=True):
            assert q["id"]==s["id"]==rr["id"]==c["problem_id"]
            assert q["id"] not in logits and s["seed"]==rr["seed"]==c["seed"]
            vals=options(q["question"])
            hit=lambda v:int(grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct)
            for stage in ("entry","first","repair"):
                a=rr["repair"]
                gen,sub=(0,0) if stage=="entry" else (d["gen"],d["sub"])
                if stage=="repair" and a:
                    gen+=a["gen"];sub+=a["sub"]
                draws=s["readouts"].get(stage)
                for count in (1,2,4):
                    pair=[]
                    for label,correction in (("raw",np.zeros(4)),("debiased",bias)):
                        value=d["value"];g=gen;t=sub
                        if draws:
                            i,generated,submitted=score(draws,correction,count)
                            if count==4:
                                assert (i,generated,submitted)==policy(draws,4)
                            value=vals[i];g+=generated;t+=submitted
                        correct=hit(value)
                        pair.append(correct)
                        key=f"{stage}/{count}/{label}/{c['seed']}"
                        totals[key].update(n=1,correct=correct,gen=g,total=g+t)
                    deltas[f"{stage}/{count}/{c['seed']}"].append(pair[1]-pair[0])
    changes={}
    for key,values in deltas.items():
        d=np.array(values);assert len(d)==23
        rng=np.random.default_rng(8845)
        boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1)
        changes[key]=dict(fixes=int((d>0).sum()),spoils=int((d<0).sum()),
                          paired_delta_95_pp=(100*np.quantile(boot,[.025,.975])).tolist())
    for key,s in expected["stats"].items():
        stage,n,seed=key.split("/")
        raw=totals[f"{stage}/{n}/raw/{seed}"]
        assert [raw[k] for k in ("correct","gen","total")]==[s[k] for k in ("correct","generated","total")]
    atomic(folder/"LABEL_POSITION_AUDIT.json",dict(independent=False,training_source=hash_file(folder/"ENTRY_GATE.json"),
        target_source=hash_file(folder/"AUDIT.json"),runner=hash_file(Path(__file__)),position_bias=bias.tolist(),
        stats=totals,paired_changes=changes,
        scope="Unsupervised main effect for A/B/C/D estimated by equally averaging row-centered logits across all four balanced presentations on 96 MMLU questions; no ground truth or ARC logits used to fit. Reuse exactly one, two or four measured prefixes, in fixed order, charge their submitted inputs and selected constrained tokens. After four presentations the positional offsets cancel identically. Conditional paired question-bootstrap intervals describe these 23 development questions. No composite policy timing."))
    print([(k,s["correct"]) for k,s in totals.items() if "/1/debiased" in k])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
