"""Run the frozen 170-question policy in actual routed batches and audit matched controls."""
from collections import Counter, defaultdict
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind, register
from fit_range_actions import arc_menu, predictor
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import panels
from run_science_entry_q import run_policy
from stage_range_training import ROOT, lines
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def audit(rows, elapsed):
    m = np.array([[r[k] for k in ("baseline_hit","hit","baseline_gen","gen","baseline_total","total","forecast_gen","forecast_total")] for r in rows])
    n = len(rows)
    base, candidate, g0, g, t0, t = m.sum(axis=0)[:6]
    z = m[np.random.default_rng(103313).integers(n, size=(20000,n))].sum(axis=1)
    changes = [100*(z[:,1]-z[:,0])/n,100*(1-z[:,3]/z[:,2]),100*(1-z[:,5]/z[:,4])]
    return dict(n=n,baseline_hits=int(base),hits=int(candidate),delta_pp=100*(candidate-base)/n,
                baseline_gen=int(g0),gen=int(g),gen_saving_pct=100*(1-g/g0),
                baseline_total=int(t0),total=int(t),total_saving_pct=100*(1-t/t0),
                baseline_seconds=elapsed[0],seconds=elapsed[1],actions=dict(Counter(r["action"] for r in rows)),
                changed=sum(r["action"]!=r["old_action"] for r in rows),
                cost_wape_pct=(100*abs(m[:,[3,5]]-m[:,6:]).sum(axis=0)/np.array([g,t])).tolist(),
                paired95=[np.quantile(x,[.025,.975]).tolist() for x in changes],
                passes=bool(100*(candidate-base)/n>=.1 and g*2<=g0))


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,model=bind(root)
    parent=root/ROOT/"range-training-mixed"
    out=parent/"live"
    out.mkdir(exist_ok=True)
    frozen=read(parent/"FROZEN.json")
    predict=predictor(frozen)
    old=word/"entry-q-live"
    old_verified=read(old/"VERIFIED.json")
    refs=panels(root,word)
    known={r["id"] for path in (word.parent/"train.jsonl",word/"training.jsonl",parent/"training.jsonl") for r in lines(path)}
    assert len(known)==170
    pilot=read(word.parent/"pilot/REGISTRATION.json")
    weights=np.array(checked_batch(word.parents[2]/"SHORT_TEXT_CALIBRATION.json",pilot["cal"])["weights"])
    reg=register(out/"REGISTRATION.json",dict(frozen=hash_file(parent/"FROZEN.json"),runner=hash_file(Path(__file__)),
            prediction=hash_file(Path(predictor.__code__.co_filename)),execution=hash_file(Path(run_policy.__code__.co_filename)),
            controls={n:v[-1] for n,v in refs.items()},old=hash_file(old/"VERIFIED.json"),q=q.sha256,
            scope="Frozen primary fit; real subbatches; preinitialized backend. Time from prompt feature extraction through action execution. Exposed development panels."))
    menu={r["id"]:r["records"] for r in arc_menu(root)}
    backend=None
    evidence={}
    details=defaultdict(lambda:defaultdict(list))
    elapsed=defaultdict(lambda:np.zeros(2))
    for name,(panel,qs,baseline,seconds,source) in refs.items():
        seed=int(Path(name).stem.split("-")[-1])
        path=out/name
        assert all(v["id"] not in known for v in qs)
        if not path.exists():
            if backend is None:
                backend,_,_=v60.gate.backend_for(REG,plan)
            batch=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),seed) for v in qs]
            start=perf_counter()
            rows=run_policy(backend,v60,batch,predict,model,weights)
            atomic(path,dict(registration=reg,source=source,wall=perf_counter()-start,rows=rows))
        batch=read(path)
        assert batch["registration"]==reg and batch["source"]==source
        evidence[name]=hash_file(path)
        elapsed[panel,seed]+=[seconds,batch["wall"]]
        old_rows=checked_batch(old/name,old_verified["receipts"][name])["rows"]
        expected,scores=predict([v["question"] for v in qs])
        for v,b,a,score in zip(qs,baseline,expected,scores,strict=True):
            k=v["id"]
            res=batch["rows"][k]
            assert b["problem_id"]==k and res["action"]==a and np.allclose(score,res["prediction"])
            hit=lambda text:int(grade_answer(text,v["answer"],v["grader"]).correct)
            base_hit=hit((b["raw"].get("answer") or {}).get("text",""))
            paid=np.array(frozen["early_means"][(103303,103307).index(seed)][1:])+1024*score[a,1:]
            row=dict(id=k,baseline_hit=base_hit,hit=hit(res["text"]),baseline_gen=b["output_tokens"],
                baseline_total=b["output_tokens"]+b["input_tokens_submitted"],gen=res["gen"],total=res["total"],
                action=int(a),old_action=old_rows[k]["action"],forecast_gen=paid[0],forecast_total=paid[1])
            if panel=="ARC-Challenge":
                row["component_hit_gen_total"]=menu[k][str(seed)][a]
            details[panel][seed].append(row)
        print(name,flush=True)
    results={}
    for panel,by_seed in details.items():
        results[panel]={}
        for seed,rows in by_seed.items():
            assert len(rows)==len({r["id"] for r in rows})=={"SciQ":26,"ARC-Challenge":23,"ARC-Easy":7}[panel]
            a=audit(rows,elapsed[panel,seed])
            if panel=="ARC-Challenge":
                a["component_matches"]=sum(r["component_hit_gen_total"]==[r["hit"],r["gen"],r["total"]] for r in rows)
            results[panel][seed]=a
    atomic(out/"VERIFIED.json",dict(independent=False,registration=reg,receipts=evidence,by_panel=results,details=details))
    for panel,ss in results.items():
        print(panel,[(a["hits"],a["baseline_hits"],a["changed"],round(a["gen_saving_pct"],2)) for a in ss.values()])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
