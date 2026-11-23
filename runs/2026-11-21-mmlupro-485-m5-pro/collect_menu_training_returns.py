"""Complete the four-action matrix on author-training items unseen by the frozen fixed16 readout."""
import fcntl
from pathlib import Path
import sys
from time import perf_counter

import portable_voc
from buy_native_answer import ROOT, SEEDS
from collect_sciq_word_reviews import bind, register
from measure_capped_original_tail import source
from measure_stream_review import batches
from mmlupro_blind_option_vectors import atomic
from mmlupro_route_confirmation import REG, options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_resume16_transfer import run_batch
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer

REL = Path("range-training-mixed/original-pairs/stratified/capped-tail/budget-split")
ACTIONS = ["fixed16", "64.160", "128.96", "original"]


def fixed_outcome(row, question):
    used = len(row["initial"]["reasoning"]) + int(row["forced"]) + len(row["suffix"])
    gen = used + row["readout"]["generated"] + sum(d["generated"] for d in row["entry"])
    resubmitted = (len(row["initial"]["prompt"]) + len(row["initial"]["reasoning"])) * int(row["forced"])
    submitted = len(row["initial"]["prompt"]) + resubmitted + row["readout"]["submitted"] + sum(d["submitted"] for d in row["entry"])
    assert row["resubmitted"] == resubmitted and row["gen"] == gen and row["total"] == gen + submitted
    return [int(grade_answer(row["text"],question["answer"],question["grader"]).correct),gen,gen+submitted]


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as original
    _,qmodel,plan,short_model=bind(root)
    split=root/ROOT/REL
    out=split/"common-menu";out.mkdir(exist_ok=True)
    originals=split.parent/"AUDIT.json"
    short=read(originals)["matrix"]
    source47=read(split/"AUDIT.json")["matrix"]
    source96=read(split/"mmlu-author-training/AUDIT.json")["rows"]
    questions,_=source(root)
    protected=set(short_model["training_ids"])
    assert not protected.intersection(source47)
    clean=set(source96)-protected
    assert len(clean)==48
    refs={n:row for n,row in batches(root,"source") if row[0]=="MMLU"}
    seal=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),original_q=qmodel.sha256,
        fixed16_model=hash_file(root/"short-option-rotation-development/live-smoke/MODEL.json"),
        fixed16_runner=hash_file(Path(run_batch.__code__.co_filename)),
        dependencies={p.name+"-"+str(i):hash_file(p) for i,p in enumerate((originals,split/"AUDIT.json",split/"mmlu-author-training/AUDIT.json"))},
        inputs={n:row[-1] for n,row in refs.items()},excluded=sorted(protected.intersection(source96)),
        eligible_mmlu=sorted(clean),seeds=list(SEEDS),actions=ACTIONS,
        scope="All 47 paired training questions and 48 eligible MMLU auxiliary-train questions with existing paid allocation and Original70 returns. Exclude the other 48 MMLU questions used in the short action's model fit. Physically run missing fixed16 on both seeds, four choices only. Mask answers until grading. No development outcomes used."))
    rows={k:dict(group="paired47",question=questions[k]["question"],states={s:{"fixed16":v["fixed16"],"original":v["original"],
        **{a:source47[k][s][a] for a in ACTIONS[1:3]}} for s,v in ss.items()}) for k,ss in short.items()}
    backend=None;receipts={}
    for name,(_,qs,_,_,h) in refs.items():
        selected=[q for q in qs if q["id"] in clean]
        if not selected:continue
        assert all(len(options(q["question"]))==4 for q in selected)
        seed=int(Path(name).stem.rsplit("-",1)[1]);f=out/name
        if not f.exists():
            if backend is None:backend,_,_=original.gate.backend_for(REG,plan)
            problems=[(Problem(q["id"],q["question"],"-987654321",q["grader"]),seed) for q in selected]
            tick=perf_counter()
            samples=run_batch(backend,original.short,problems,short_model)
            atomic(f,dict(registration=seal,control=h,rows=samples,seconds=perf_counter()-tick))
        d=read(f);assert d["registration"]==seal and d["control"]==h;receipts[name]=hash_file(f)
        for q,v in zip(selected,d["rows"],strict=True):
            k=q["id"];assert k==v["id"] and seed==v["seed"]
            row=rows.setdefault(k,dict(group="mmlu48",question=q["question"],states={}))
            assert str(seed) not in row["states"]
            row["states"][str(seed)]={**source96[k][str(seed)],"fixed16":fixed_outcome(v,q)}
        print(name,flush=True)
    assert len(rows)==95 and all(set(v["states"])==set(map(str,SEEDS)) for v in rows.values())
    atomic(out/"TRAINING.json",dict(registration=seal,receipts=receipts,actions=ACTIONS,rows=rows))
    print("paired questions",len(rows),"new outcomes",len(clean)*2)

if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
