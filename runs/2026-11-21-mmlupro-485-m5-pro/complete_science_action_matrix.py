"""Complete the four-action source panel with the missing stand-alone short answer."""
import fcntl
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import portable_voc
from collect_sciq_word_reviews import bind,register,roster
from measure_native_resume import training_inputs
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import REG,options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from run_compact_short_text_policy import cheap
from voc_baseline.data import Problem
from voc_baseline.grading import grade_answer


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    word,q,plan,_=bind(root);src=word.parent;out=word/"action-matrix";out.mkdir(exist_ok=True)
    spec=read(src/"pilot/REGISTRATION.json")
    w=np.array(checked_batch(src.parent.parent/"SHORT_TEXT_CALIBRATION.json",spec["cal"])["weights"])
    assert hash_file(Path(cheap.__code__.co_filename))==spec["short_runner"]
    p16=word/"resume16";p64=word/"resume64";a16=read(p16/"AUDIT.json");a64=read(p64/"AUDIT.json")
    status=read(word/"arc-resume-menu/AUDIT.json")
    assert status["menu"]["early_16_64"]=={} and status["menu"]["early_16_64_short"]
    reg=register(out/"REGISTRATION.json",dict(runner=hash_file(Path(__file__)),word=hash_file(word/"REGISTRATION.json"),
        digit=hash_file(src/"paired/AUDIT.json"),r16=hash_file(p16/"AUDIT.json"),r64=hash_file(p64/"AUDIT.json"),
        cheap=spec["short_runner"],calibration=spec["cal"],q=q.sha256,
        scope="Training only. Measure the missing stand-alone short action on the 78 word-form SciQ questions, both seeds. Join with early, 16, 64 returns. Decision at prompt entry is free of draft features. For always-resume, skip preliminary numeric readout; a forced stop still pays whole prefix resubmission."))
    import json
    source={v["id"]:v for v in map(json.loads,(src/"train.jsonl").read_text().splitlines())}
    source.update({v["id"]:v for v in roster(word,"training")})
    b=None;matrix={};receipts={}
    for name,h,es in training_inputs(src,word):
        label,bn=name.split("-",1);seed=int(Path(bn).stem.split("-")[-1])
        zs=checked_batch(p64/name,a64["receipts"][name])["rows"]
        caps=checked_batch(p16/name,a16["receipts"][name])["rows"]
        if label=="digit":
            file=("pilot/" if bn.startswith("000-") else "paired/")+bn
            shorts=checked_batch(src/file,h)["arms"]["short"]["rows"]
        else:
            f=out/bn;qs=[source[e["id"]] for e in es]
            if not f.exists():
                if b is None:b,_,_=v60.gate.backend_for(REG,plan)
                ps=[(Problem(v["id"],v["question"],"-987654321",v["grader"]),seed) for v in qs]
                t=perf_counter();rows,ledger=cheap(b,v60,ps,w)
                atomic(f,dict(registration=reg,source=h,rows=rows,ledger=ledger,seconds=perf_counter()-t))
            actual=read(f);assert actual["registration"]==reg and actual["source"]==h
            shorts=actual["rows"];receipts[bn]=hash_file(f)
            assert sum(x["gen"] for x in shorts.values())==actual["ledger"]["gen"]
        for e in es:
            n=e["native"];k=n["id"];v=source[k];sh=shorts[k];vals=options(v["question"])
            def grade(i):return int(grade_answer(r"\boxed{"+vals[i]+"}",v["answer"],v["grader"]).correct)
            er=[grade(e["i"]),e["gen"],e["total"]]
            if k in zs:
                assert n["forced"] and k in caps
                z=zs[k];a=caps[k];before=n["readout"]
                br=[grade(a["choice"]),a["gen"],a["total"]]
                lr=[grade(z["choice"]),e["gen"]+z["extra"]-before["generated"],
                    e["total"]+z["extra_total"]-before["generated"]-before["submitted"]]
            else:
                assert not n["forced"] and k not in caps;br=lr=er
            sr=[grade(sh["choice"]),sh["gen"],sh["gen"]+sh["sub"]]
            assert sr[0]==int(grade_answer(sh["answer"],v["answer"],v["grader"]).correct)
            matrix.setdefault(k,{})[seed]=[er,br,lr,sr]
    assert len(matrix)==138 and all(len(v)==2 for v in matrix.values())
    atomic(out/"MATRIX.json",dict(independent=False,training_only=True,registration=reg,receipts=receipts,
        arms=["early","resume16","resume64","short"],columns=["correct","generated","submitted_plus_generated"],
        matrix=matrix,scope="138 questions, two seeds, four actions. resume16/64 complete path costs reconstructed from measured branch receipts. Other paths fully measured. No end-to-end timing inferred from individual branch costs."))
    print(len(matrix),"questions",len(receipts),"new physical batches",flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    with (root/"short-option-rotation-development/worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(root)
