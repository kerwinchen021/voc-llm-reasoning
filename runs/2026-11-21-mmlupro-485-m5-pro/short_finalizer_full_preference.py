"""Acquire the frozen preference finalizer on all exposed MMLU-Pro development groups."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS
from short_finalizer_adapter_probe import candidate
import portable_voc


def run(root):
    import mlx.core as mx
    from mlx_lm.utils import load
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic, parent, read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger

    prior=root/"mmlupro-477-route-confirmation"
    reference=read(prior/"AUDIT.json")
    training=root/"mmlupro-short-finalizer-preference-development"
    train=read(training/"TRAINING_AUDIT.json")
    probe=training/"paired_probe"
    sample=read(probe/"AUDIT.json")
    assert read(probe/"manifest.json")["status"]=="complete"
    assert portable_voc.hash_file(training/"adapter"/"adapters.safetensors")==train["final_adapter_sha256"]
    lock=portable_voc.hash_file(REG)
    inputs=portable_voc.verify_inputs(REG,lock)
    recipe={
        "registration":lock,"runner":portable_voc.hash_file(Path(__file__)),
        "candidate_runner":portable_voc.hash_file(Path(candidate.__code__.co_filename)),
        "training":portable_voc.hash_file(training/"TRAINING_AUDIT.json"),
        "probe":portable_voc.hash_file(probe/"AUDIT.json"),
        "original70":portable_voc.hash_file(prior/"AUDIT.json"),
        "scope":"Full 477-question development completion. Keep 128 questions from physically measured "
                "matched probe batches and run the remaining complete groups with the fixed preference adapter. "
                "The shared original base generates all native 64-token states and handles later recovery. "
                "Report per-seed generated, input-inclusive total tokens, and measured batch time. "
                "Probe and complement run in separate windows. The 847 confirmation questions remain sealed.",
    }
    out=training/"full_development"
    ledger=out/"batches"
    ledger.mkdir(parents=True,exist_ok=True)
    manifest=out/"manifest.json"
    if manifest.exists():
        assert read(manifest)["registration"]==recipe
    tracker=dict(registration=recipe,status="running",states=0,new_states=0,errors=0,target=954,started=utc())
    atomic(manifest,tracker)
    all_hashes={}
    totals=defaultdict(list)
    try:
        backend, router, bank=v60.gate.backend_for(REG,inputs)
        model,_=load(str(portable_voc.MODEL.parent),adapter_path=str(training/"adapter"))
        model.set_dtype(mx.float16)
        mx.eval(model.parameters())
        scorer=load_score_module(Path(inputs["scorer_path"]))
        for name,digest in sorted(reference["verified_batches"].items()):
            original=prior/"batches"/name
            assert portable_voc.hash_file(original)==digest
            old=read(original)
            ids,seed=old["ids"],old["seed"]
            path=ledger/name
            archive=sample["batches"].get(name)
            if not path.exists():
                if archive:
                    stored=probe/"batches"/name
                    assert portable_voc.hash_file(stored)==archive
                    already=read(stored)
                    assert (already["ids"],already["seed"],already["source_batch"])==(ids,seed,digest)
                    arm=already["arms"]["preference_short"]
                else:
                    pairs=[(bank[q],seed) for q in ids]
                    meter=RequestLedger(backend)
                    start=perf_counter()
                    states=v60.checkpoint(meter,pairs,64)
                    prefix_s=perf_counter()-start
                    arm=candidate(backend,model,router,pairs,states,v60,inputs,scorer)
                    arm["wall"]=arm["phase_seconds"]+prefix_s
                    arm["generated"]+=meter.generated
                    arm["submitted"]+=meter.submitted
                atomic(path,dict(ids=ids,seed=seed,source_batch=digest,archived_probe_sha256=archive,**arm))
            new=read(path)
            assert (new["ids"],new["seed"],new["source_batch"],new["archived_probe_sha256"])==(ids,seed,digest,archive)
            control=old["arms"]["original70"]
            correct=[]
            for q,a,b in zip(ids,control["rows"],new["rows"],strict=True):
                assert all((v["problem_id"],v["seed"])==(q,seed) for v in (a,b))
                outcome=(parent.regrade(a,bank[q])[0],int(v60.short.score(bank[q],b["accepted"])))
                assert outcome==(a["correct"],b["correct"])
                assert b["output_tokens"]==sum(b["ledger"].values())
                correct.append(outcome)
            assert new["generated"]==sum(row["output_tokens"] for row in new["rows"])
            totals[seed].append([len(ids),*np.sum(correct,axis=0),control["generated"],new["generated"],
                                 control["submitted"],new["submitted"],control["wall"],new["wall"]])
            all_hashes[name]=portable_voc.hash_file(path)
            tracker.update(states=tracker["states"]+len(ids),new_states=tracker["new_states"]+(0 if archive else len(ids)),updated=utc())
            atomic(manifest,tracker)
            print(json.dumps({k:tracker[k] for k in ("states","new_states","target")}),flush=True)
        assert tracker["states"]==954 and tracker["new_states"]==698
        effects={}
        for seed in SEEDS:
            groups=np.array(totals[seed])
            n,oc,nc,og,ng,oi,ni,ot,nt=groups.sum(axis=0)
            draws=np.random.default_rng(103663).integers(len(groups),size=(10000,len(groups)))
            samples=groups[draws].sum(axis=1)
            errors=(samples[:,2]-samples[:,1])*100/samples[:,0]
            delta=(nc-oc)*100/n
            saving=100*(1-ng/og)
            effects[seed]=dict(
                n=int(n),original_correct=int(oc),candidate_correct=int(nc),
                original_accuracy_pct=100*oc/n,candidate_accuracy_pct=100*nc/n,accuracy_delta_pp=delta,
                accuracy_ci95_pp=np.quantile(errors,[.025,.975]).tolist(),
                original_generated_per_question=og/n,candidate_generated_per_question=ng/n,
                generated_saving_pct=saving,original_total_per_question=(og+oi)/n,
                candidate_total_per_question=(ng+ni)/n,total_saving_pct=100*(1-(ng+ni)/(og+oi)),
                original_seconds_per_question=ot/n,candidate_seconds_per_question=nt/n,
                meets_primary=bool(delta>=.10 and saving>=50),
            )
        atomic(out/"AUDIT.json",dict(by_seed=effects,batch_hashes=all_hashes,scope=recipe["scope"],finished=utc()))
        tracker["status"]="complete"
        print(json.dumps(effects,indent=2))
    except BaseException as error:
        tracker.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        tracker["updated"]=utc()
        atomic(manifest,tracker)


if __name__=="__main__":
    run(Path(sys.argv[1]))
