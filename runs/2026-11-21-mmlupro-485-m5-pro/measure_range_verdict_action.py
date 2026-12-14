"""Add one measured action: judge each offered number against the original stem."""
from collections import Counter
import fcntl
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import portable_voc

from collect_sciq_word_reviews import bind,register
from fit_range_actions import sources
from fit_science_entry_q import learn
from fit_sciq_short_purchase import folds
from mmlupro_balanced_readout_development import label_logits
from mmlupro_blind_option_vectors import atomic
from mmlupro_cap512_absolute_verifier import TEMPL
from mmlupro_exact_correction import stem
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from stage_range_training import ROOT,lines
from voc_baseline.grading import grade_answer


def measure(backend,questions):
    tokens=[backend.encode(" "+v) for v in ("Yes","No")]
    assert all(len(v)==1 for v in tokens)
    rows={}
    for q in questions:
        vals=options(q["question"])
        prompts=[backend.prepare_control(TEMPL.format(stem(q["question"]),v)) for v in vals]
        scores=label_logits(backend,prompts,[v[0] for v in tokens])
        assert scores.shape==(4,2) and np.isfinite(scores).all()
        choice=int(np.argmax(scores[:,0]-scores[:,1]))
        ans=r"\boxed{"+vals[choice]+"}"
        emit=len(backend.encode(vals[choice]+"}"))
        rows[q["id"]]=dict(logits=scores.tolist(),inputs=[len(p) for p in prompts],choice=choice,text=ans,
                          emit=emit,gen=4+emit,total=sum(map(len,prompts))+4+emit)
    return rows


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root)
    base=root/ROOT/"range-training-mixed";out=base/"verdict";out.mkdir(exist_ok=True)
    source=sources(root);idx={r["id"]:r for r in source}
    bank=lines(word.parent/"train.jsonl")+lines(word/"training.jsonl")+lines(base/"training.jsonl")
    assert len(idx)==len(bank)==170
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),prior=hash_file(base/"FROZEN.json"),
       matrix=hash_file(base/"actions/MATRIX.json"),q=q.sha256,template=TEMPL,
       gate="On identical grouped fivefold source splits the five-action Q must at least match four-action Q correctness in both seeds and lower generated tokens in both. No developer or independent target questions in initial measurement.",
       scope="Four deterministic Yes/No next-token readouts per question; one physical batch of four complete prompts per question. Use max Yes minus No; charge one generated verdict per prompt and the encoded selected numeric suffix as output. Shared deterministic observation for both counterfactual seed bills."))
    batch_path=out/"TRAINING.json"
    if not batch_path.exists():
        b,_,_=v60.gate.backend_for(REG,plan)
        start=perf_counter();rows=measure(b,bank)
        atomic(batch_path,dict(registration=reg,rows=rows,wall_seconds=perf_counter()-start))
    receipt=read(batch_path);assert receipt["registration"]==reg
    gold={r["id"]:r for r in bank}
    alternative=[]
    for r in source:
        k=r["id"];v=receipt["rows"][k];g=gold[k]
        hit=int(grade_answer(v["text"],g["answer"],g["grader"]).correct)
        priced=[hit,v["gen"],v["total"]]
        alternative.append(dict(r,outcomes=[[*s[:3],priced] for s in r["outcomes"]]))
    cv=folds(source,5)
    selection=np.zeros(len(bank),int);old=np.zeros(len(bank),int)
    for j in range(5):
        tr=[i for i,r in enumerate(source) if cv[r["id"]]!=j];te=[i for i,r in enumerate(source) if cv[r["id"]]==j]
        test=[source[i] for i in te]
        old[te],four=learn([source[i] for i in tr],test)
        _,additional=learn([alternative[i] for i in tr],test)
        assert np.allclose(four[:,:3],additional[:,:3],atol=1e-10)
        combined=np.concatenate([four,additional[:,3:4]],axis=1)
        selection[te]=np.argmax(combined[:,:,0]-.1*combined[:,:,1],axis=1)
    data=np.array([r["outcomes"] for r in source]);binary=np.array([r["outcomes"] for r in alternative])[:,:,3:4]
    joined=np.concatenate([data,binary],axis=2)
    actual=joined[np.arange(len(bank)),:,selection,:].sum(axis=0)
    previous=data[np.arange(len(bank)),:,old,:].sum(axis=0)
    expected=read(base/"ABLATIONS.json")["configs"]["both"]["source_cv"]["actual"]
    assert np.array_equal(previous,expected)
    passed=bool(np.all(actual[:,0]>=previous[:,0]) and np.all(actual[:,1]<previous[:,1]))
    result=dict(independent=False,registration=reg,receipt=hash_file(batch_path),n=len(bank),physical_verdicts=len(bank)*4,
                single_arm=binary.sum(axis=0)[:,0,:].tolist(),old_cv=previous.tolist(),new_cv=actual.tolist(),
                actions=np.bincount(selection,minlength=5).tolist(),eligible_for_live=passed)
    atomic(out/"SOURCE_CV.json",result);print(result)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
