"""Change only the native checkpoint sampler in the matched v60 development groups."""

from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np

from mathbench_choice_readout import load_score_module
from mmlupro_route_confirmation import REG, SEEDS, late_choice
import portable_voc


TEMPERATURES=(0.,.25,.40)


def run(root):
    portable_voc.bridge()
    from stochastic_voc import evidence_restart as v60
    from stochastic_voc.budget_online import utc
    from stochastic_voc.mmlupro_numeric_control_online import atomic,read
    from stochastic_voc.mmlupro_repaired_finalization import RequestLedger
    from voc_baseline.inference import derived_seed

    control=root/"mmlupro-477-route-confirmation"
    fixed=root/"mmlupro-477-full-batch-development"
    prior=root/"mmlupro-budget-split-development"
    out=root/"mmlupro-prefix-sampling-development"
    out.mkdir(exist_ok=True)
    (out/"batches").mkdir(exist_ok=True)
    names=sorted(read(prior/"AUDIT.json")["batches"])
    checks={p:read(p/"AUDIT.json") for p in (control,fixed)}
    reg=portable_voc.hash_file(REG)
    plan=portable_voc.verify_inputs(REG,reg)
    sampling_code=Path("work/p12-mlx-backend.py")
    frozen={"registration":reg,"sources":{p.name:portable_voc.hash_file(p/"AUDIT.json") for p in checks},
            "groups":names,"code_sha256":portable_voc.hash_file(Path(__file__)),
            "backend_sha256":portable_voc.hash_file(sampling_code),"temperatures":list(TEMPERATURES),
            "native_tokens":64,"answer_cap":v60.FIRST_CAP,
            "scope":"Compare new native prefix temperatures on the same full groups and seeds as the earlier development branch recordings. The answer, repair and fallback sampling rules are unchanged. Replayed endpoint comparisons are development estimates."}
    manifest=out/"manifest.json"
    if manifest.exists():
        assert read(manifest)["frozen"]==frozen
    backend,router,bank=v60.gate.backend_for(REG,plan)
    sampling=backend.sampling
    assert sampling.temperature==.6
    scorer=load_score_module(Path(plan["scorer_path"]))
    stats={"frozen":frozen,"status":"running","states":0,"target":256,"errors":0,"started":utc()}
    atomic(manifest,stats)
    blocks={}
    hashes={}
    try:
        for name in names:
            a,b=control/"batches"/name,fixed/"batches"/name
            assert portable_voc.hash_file(a)==checks[control]["verified_batches"][name]
            assert portable_voc.hash_file(b)==checks[fixed]["batch_hashes"][name]
            exact,short=read(a),read(b)
            ids,seed=exact["ids"],exact["seed"]
            assert (short["ids"],short["seed"])==(ids,seed)
            pairs=[(bank[q],seed) for q in ids]
            p=out/"batches"/name
            if not p.exists():
                arms={}
                order=list(TEMPERATURES)
                random.Random(derived_seed(seed,name,"native-prefix-temperature-order")).shuffle(order)
                for temperature in order:
                    meter=RequestLedger(backend)
                    tick=perf_counter()
                    backend.sampling=replace(sampling,temperature=temperature)
                    try:
                        states=v60.checkpoint(meter,pairs,64)
                    finally:
                        backend.sampling=sampling
                    answers=v60.decode(meter,pairs,states,0.,v60.FIRST_CAP,plan["phase"])
                    rows=v60.candidate(meter,router,pairs,states,answers,plan["locked_v60_arm"])
                    input_charge,output_charge=late_choice(backend,v60.short,pairs,states,rows,scorer)
                    wall=perf_counter()-tick
                    assert sum(row["output_tokens"] for row in rows)==meter.generated+output_charge
                    arms[str(temperature)]={"rows":rows,"generated":meter.generated+output_charge,
                                             "submitted":meter.submitted+input_charge,"wall":wall}
                atomic(p,dict(ids=ids,seed=seed,arms=arms,order=order))
            data=read(p)
            assert (data["ids"],data["seed"])==(ids,seed)
            hashes[name]=portable_voc.hash_file(p)
            joined={"original70":exact["arms"]["original70"],"0.6":short,**data["arms"]}
            totals={}
            for label,arm in joined.items():
                for q,row in zip(ids,arm["rows"],strict=True):
                    assert (row["problem_id"],row["seed"])==(q,seed)
                    if label!="original70":
                        assert v60.short.score(bank[q],row["accepted"])==row["correct"]
                        assert row["output_tokens"]==sum(row["ledger"].values())
                assert arm["generated"]==sum(row["output_tokens"] for row in arm["rows"])
                totals[label]=[sum(int(r["correct"]) for r in arm["rows"]),
                               arm["generated"],arm["submitted"],arm["wall"]]
            blocks[name,seed]=totals
            stats["states"]+=len(ids)
            atomic(manifest,stats)
            print(json.dumps({"states":stats["states"],"target":stats["target"]}),flush=True)
        assert stats["states"]==256
        stats["status"]="complete"
    except BaseException as error:
        stats.update(status="interrupted",errors=1,error=f"{type(error).__name__}: {error}")
        raise
    finally:
        stats["updated"]=utc()
        atomic(manifest,stats)
    summary={}
    for seed in SEEDS:
        groups=[v for (_,s),v in blocks.items() if s==seed]
        assert len(groups)==16
        estimates={}
        a,c=(sum(np.array(g[n]) for g in groups) for n in ("original70","0.6"))
        rr=np.random.default_rng(103469).integers(len(groups),size=(10000,len(groups)))
        for label in (str(t) for t in TEMPERATURES):
            result=sum(np.array(g[label]) for g in groups)
            bootstrap=100*np.array([g[label][0]-g["0.6"][0] for g in groups])[rr].sum(axis=1)/128
            estimates[label]=dict(original_correct=int(a[0]),current_short_correct=int(c[0]),
                                  correct=int(result[0]),delta_pp_vs_original70=100*(result[0]-a[0])/128,
                                  delta_pp_vs_current_short=100*(result[0]-c[0])/128,
                                  paired_ci95_pp_vs_current_short=np.quantile(bootstrap,[.025,.975]).tolist(),
                                  generated_saving_pct_vs_original70=100*(1-result[1]/a[1]),
                                  total_saving_pct_vs_original70=100*(1-(result[1]+result[2])/(a[1]+a[2])),
                                  generated_per_question=result[1]/128)
        summary[seed]=estimates
    atomic(out/"AUDIT.json",dict(by_seed=summary,verified_batches=hashes,scope=frozen["scope"]))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

