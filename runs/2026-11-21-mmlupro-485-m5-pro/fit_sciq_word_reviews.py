"""Select and freeze a rule using 60 digit and 78 word-form training questions only."""
import sys
from pathlib import Path
import numpy as np
from calibrate_disputed_rotations import configure,data,evaluate,fit,folds,predict,report
from collect_sciq_word_reviews import register,roster
from combine_native_rotation_evidence import centered
from fuse_short_entry_answers import aligned
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from voc_baseline.grading import grade_answer


def record(e):
    return dict(id=e["id"],seed=e["seed"],base=e["i"],gen=e["gen"],total=e["total"],draws=e["draws"],control=None,
                x=np.column_stack([np.eye(4)[e["i"]],centered(e["native"]["readout"]["scores"]),aligned(e["entry"])]))


def answer(r,config,bias,weights):
    z=configure([r],config,bias)[0]
    i=int((z["x"]@weights).argmax()) if config[0] and z["draws"] else z["base"]
    return z,i


def fit_policy(root):
    src=root/"short-option-rotation-development/mmlu-transfer/science-training/sciq"
    out=src/"word-numbers"
    word={q["id"]:q for q in roster(out,"training")}
    old=data(src);new=[]
    audit=read(out/"training/AUDIT.json")
    for n,h in audit["receipts"].items():
        b=checked_batch(out/"training"/n,h)
        assert b["registration"]==audit["registration"]
        for e in b["rows"]:
            r=record(e);q=word[r["id"]]
            labels=[grade_answer(r"\boxed{"+v+"}",q["answer"],q["grader"]).correct for v in options(q["question"])]
            assert sum(labels)==1
            r["gold"]=labels.index(True);new.append(r)
    rows=old+new
    assert len({r["id"] for r in rows})*2==len(rows)==276
    separate={}
    for name,train,test in [("digit_to_word",old,new),("word_to_digit",new,old)]:
        c,_=evaluate(train,5)
        separate[name]=dict(config=c,by_seed=report(predict(train,test,c)))
    grp=folds(rows,5);nested=[];configs=[]
    for fold in range(5):
        train=[r for r in rows if grp[r["id"]]!=fold]
        c,_=evaluate(train,4)
        configs.append(c)
        nested.extend(predict(train,[r for r in rows if grp[r["id"]]==fold],c))
    nest=report(nested);c,grid=evaluate(rows,5)
    if not all(s["correct"]>s["early"] for s in nest.values()):
        c=(0,False)
    bias,weights=fit(rows,c)
    # Forecast means precomputed from training rows only, before development inference.
    forecasts={}
    for seed in (103303,103307):
        train=[r for r in configure(rows,c,bias) if r["seed"]==seed]
        forecasts[seed]={"candidate":{k:sum(r[k] for r in train)/len(train) for k in ("gen","total")}}
        pilot=read(src/"pilot/AUDIT.json")["by_seed"][str(seed)]["original"]
        forecasts[seed]["original"]={"gen":pilot["generated"]/pilot["n"],"total":pilot["total"]/pilot["n"]}
    outpath=out/"FROZEN.json"
    obj=dict(runner=hash_file(Path(__file__)),training=audit["registration"],word=hash_file(out/"training/AUDIT.json"),
        digit=hash_file(src/"disputed-trace/AUDIT.json"),roster=hash_file(out/"REGISTRATION.json"),config=list(c),
        bias=bias.tolist(),weights=weights.tolist(),forecasts=forecasts,outer_configs=configs,grouped_folds=grp,
        nested=nest,cross_form=separate,source_cv={str(k):v for k,v in grid.items()},independent=False,
        rule="Five question-grouped outer folds, four inner. Fallback to native early when either pooled outer seed has no net gain. Form holdouts are diagnostics. Freeze before any development model output. Cost forecasts are seed-specific training means; Original70 mean has only eight training controls.")
    # JSON converts integer keys and tuples. Compare the canonical JSON representation on retries.
    import json
    register(outpath,json.loads(json.dumps(obj)))
    print("cross form",separate,"nested",nest,"frozen",c,flush=True)


if __name__=="__main__":fit_policy(Path(sys.argv[1]).resolve())
