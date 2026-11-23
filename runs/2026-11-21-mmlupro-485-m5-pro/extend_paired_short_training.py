"""Extend matched post-draft training actions on archived MMLU development controls."""
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from arc_short_vote_development import draw_group, SEEDS
from fit_sequential_short_vote import observe
from fit_short_repair_value import data, fit, predict, evaluate
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import repair
from voc_baseline.config import DataConfig
from voc_baseline.data import load_problems
from voc_baseline.grading import grade_answer
import portable_voc

HASH = portable_voc.hash_file


def assemble(problem, draw, ctrl, second, section):
    assert problem.id == draw["id"] == ctrl["problem_id"] == second["id"]
    assert ctrl["seed"] == second["seed"] and draw["value"] == second["first"]
    def grade(value):
        return int(grade_answer(r"\boxed{"+value+"}",problem.answer,problem.grader).correct)
    readout = draw["readout"] or {}
    assert draw["gen"] == len(draw["draft_ids"]) + readout.get("generated",0)
    assert draw["sub"] == draw["prompt_tokens"] + readout.get("submitted",0)
    first = np.array([grade(draw["value"]), draw["gen"], draw["sub"]+draw["gen"]])
    control = np.array([int(ctrl["correct"]),ctrl["output_tokens"],ctrl["output_tokens"]+ctrl["input_tokens_submitted"]])
    a = second["repair"]
    assert (a is not None) == (draw["readout"] is not None)
    fixed = first.copy()
    if a:
        ro = a["readout"] or {}
        assert a["gen"] == len(a["ids"])+ro.get("generated",0)
        assert a["sub"] == a["prompt_len"]+ro.get("submitted",0)
        fixed += np.array([0,a["gen"],a["gen"]+a["sub"]])
        fixed[0] = grade(a["value"])
    restart = first + control
    restart[0] = control[0]
    return dict(id=problem.id,panel=section,seed=ctrl["seed"],allowed=bool(a),control=control,
                x=observe(problem.question,draw),v=np.stack([first,fixed,restart]))


def comparison(rows, before, after, price):
    assert {r["id"] for r in rows}.isdisjoint(r["id"] for r in before+after)
    results = {}
    choices = []
    for label, train in (("before",before),("after",after)):
        scores, selected = evaluate(rows,predict(rows,fit(train)),price)
        results[label] = scores
        choices.append(selected)
    changes = Counter()
    for r in rows:
        k = r["id"]+"/"+str(r["seed"])
        changes[r["panel"]+"/"+str(r["seed"])] += choices[0][k] != choices[1][k]
    return dict(**results,changed=changes,choices=choices)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    q,plan,_,_,bound = inputs(root,portable_voc.MODEL.parent)
    first = root/"first-short-transfer-development/REGISTRATION.json"
    prior = read(first)
    dest = root/"additional-short-repair-development"
    dest.mkdir(exist_ok=True)
    lock = (dest/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    splits, manifests, banks, original_json = {}, {}, {}, {}
    for section,name in zip(("old","fresh"),PANELS,strict=True):
        base = root/name
        m = base/"metal/manifest.json"
        ro = base/"cohort.jsonl"
        assert HASH(m)==prior["sources"][section]["manifest"] and HASH(ro)==prior["sources"][section]["roster"]
        manifest = read(m)
        assert manifest["status"]=="complete"
        manifests[section]=manifest["receipts"]
        prefixes = {f.rsplit("-",1)[0] for f in manifest["receipts"]} - set(prior["plans"][section])
        assert len(prefixes)==8
        splits[section] = sorted(sorted(prefixes,key=lambda f:sha256(f"short-paired-extension-v1/{section}/{f}".encode()).digest())[:2])
        problems,_=load_problems(DataConfig(source="jsonl",split="train",partition="all",limit=None,path=str(ro)))
        banks[section]={p.id:p for p in problems}
        original_json[section]={r["id"]:r for r in map(json.loads,ro.read_text().splitlines())}
    price = .5
    reg = dest/"REGISTRATION.json"
    design = dict(runner=HASH(Path(__file__)), parents=prior["sources"], previous=HASH(first), selected=splits,
                  model=bound["files"],q=q.sha256,seeds=list(SEEDS),price=price,action_code=[HASH(Path(f.__code__.co_filename)) for f in (draw_group,repair)],
                  scope="Two unseen baseline batches per MMLU development group, chosen by hash of batch name only. Run missing first drafts and eligible repairs; reuse complete archived Original70. Compare identical five-head learner at previously used price 0.5 before/after adding both groups on ARC, and before/after adding the other source on each new batch group. Keep 105 formal questions and the 128 CUDA task untouched.")
    if reg.exists():assert read(reg)==design
    else:atomic(reg,design)
    binding=HASH(reg)
    prior_rows=data(root)
    backend=None
    acquired={};billing=Counter();receipts={}
    for section,name in zip(("old","fresh"),PANELS,strict=True):
        folder=dest/section;folder.mkdir(exist_ok=True)
        acquired[section]=[]
        for prefix in splits[section]:
            for seed in SEEDS:
                fname=f"{prefix}-{seed}.json";path=folder/fname
                h=manifests[section][fname]
                base=checked_batch(root/name/"metal/batches"/fname,h)
                assert seed==base["seed"] and len(base["ids"])==8
                controls=base["arms"]["original70"]["rows"]
                pairs=[(banks[section][k],seed) for k in base["ids"]]
                if not path.exists():
                    if backend is None:backend,_,_=v60.gate.backend_for(REG,plan)
                    start=perf_counter()
                    draws=draw_group(backend,v60.short,pairs,0)
                    first_sec=perf_counter()-start
                    parts=[(original_json[section][k],d,c) for k,d,c in zip(base["ids"],draws,controls,strict=True)]
                    fixes=repair(backend,v60.short,parts)
                    atomic(path,dict(registration=binding,base=h,ids=base["ids"],draws=draws,fixes=fixes,first_seconds=first_sec))
                item=read(path)
                assert (item["base"],item["registration"],item["ids"])==(h,binding,base["ids"])
                for (p,_),d,c,a in zip(pairs,item["draws"],controls,item["fixes"]["rows"],strict=True):
                    r=assemble(p,d,c,a,section)
                    acquired[section].append(r)
                    billing.update(first=1,repairs=int(r["allowed"]),generated=int(r["v"][1,1]),total=int(r["v"][1,2]))
                billing.update(seconds=item["first_seconds"]+item["fixes"]["seconds"])
                receipts[section+"/"+fname]=HASH(path)
                print(section,fname,flush=True)
    old=prior_rows["old"]+prior_rows["fresh"];added=acquired["old"]+acquired["fresh"]
    assert len({r["id"] for r in added})==32 and len({(r["id"],r["seed"]) for r in added})==len(added)==64
    assert {r["id"] for r in added}.isdisjoint(r["id"] for r in old+prior_rows["ARC"])
    results={"ARC":comparison(prior_rows["ARC"],old,old+added,price)}
    for section,other in (("old","fresh"),("fresh","old")):
        # The old training pools exclude every new question; this assesses marginal
        # training benefit on a disjoint set within the historical MMLU source.
        results[section]=comparison(acquired[section],old,old+acquired[other],price)
    atomic(dest/"AUDIT.json",dict(independent=False,registration=binding,receipts=receipts,collection_cost=billing,
           comparisons=results,previous_training_questions=64,expanded_training_questions=96,
           scope="ARC is a repeatedly examined development panel. New held MMLU groups have 16 questions each; each comparison adds only 16 from the opposite group. Full restart cost includes initial draft. Timings are collected first plus eligible repair component batches, not deployment wall time."))
    print(billing)
    for name,result in results.items():print(name,result["changed"],[(k,s["correct"],s["generated"]) for k,s in result["after"].items()])


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve())
