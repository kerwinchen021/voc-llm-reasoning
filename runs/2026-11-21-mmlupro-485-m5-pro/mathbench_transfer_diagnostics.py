"""Compute paired development intervals and ablate both steps of the frozen transfer policy."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from mathbench_transfer_fit import features
from mathbench_late_route import scores
from mathbench_route_development import read_inputs
from mathbench_v60_confirmation import REG


def run(root):
    dev, late = (root/"mathbench-v60-confirmation",root/"mathbench-late-choice-development")
    frozen = json.loads((root/"mathbench_transfer_fit.json").read_text())
    records,seeds,_,hit,gen = read_inputs(REG.with_name("cohort257.jsonl"),dev)
    x = np.stack([features(row) for row in records])
    fold = np.array([int(sha256(r["id"].encode()).hexdigest()[:8],16)%5 for r in records])
    rechecked = {}
    for path in sorted((late/"batches").glob("*.json")):
        for row in json.loads(path.read_text())["rows"]:
            key = row["question"],row["seed"]
            assert key not in rechecked
            rechecked[key] = row
    hit_after, gen_after = hit.copy(),gen.copy()
    for i,q in enumerate(records):
        for j,s in enumerate(seeds):
            data = rechecked[q["id"],s]
            assert data["v60"]==[int(hit[i,j,1]),int(gen[i,j,1])]
            if data["branch"]:
                choice = data["branch"]["numeric"]
                hit_after[i,j,1] = choice["correct"]
                gen_after[i,j,1] += choice["output_tokens"]
    target = np.column_stack(((hit_after[:,:,0]-hit_after[:,:,1]).mean(axis=1),
                              (gen_after[:,:,0]-gen_after[:,:,1]).mean(axis=1),
                              gen_after[:,:,0].mean(axis=1),gen_after[:,:,1].mean(axis=1)))
    picked = np.zeros(len(records),dtype=bool)
    for key, model in frozen["outer_fit_settings"].items():
        f = int(key)
        if model["cut"] is not None:
            picked[fold==f] = scores(x,target,fold!=f,fold==f,model["penalty"])>=model["cut"]
    selected_hit = np.where(picked[:,None],hit[:,:,0],hit_after[:,:,1])
    selected_gen = np.where(picked[:,None],gen[:,:,0],gen_after[:,:,1])
    assert selected_hit.sum(axis=0).tolist()==[frozen["nested_crossfit_development"]["correct"][str(s)] for s in seeds]
    assert picked.sum()==frozen["nested_crossfit_development"]["original70_count"][str(seeds[0])]
    sampled = np.random.default_rng(103319).integers(len(records),size=(20000,len(records)))

    def intervals(after, spend):
        diff = after-hit[:,:,0]
        a = 100*diff[sampled].mean(axis=1)
        b = 100*(1-spend[sampled].sum(axis=1)/gen[:,:,0][sampled].sum(axis=1))
        return {
            str(s):{
                "correct":int(after[:,j].sum()),"delta_pp":100*float(diff[:,j].mean()),
                "delta_pp_ci95":np.quantile(a[:,j],[.025,.975]).tolist(),
                "gen_saving_pct":100*(1-float(spend[:,j].sum()/gen[:,j,0].sum())),
                "gen_saving_pct_ci95":np.quantile(b[:,j],[.025,.975]).tolist(),
            } for j,s in enumerate(seeds)
        }

    report = {
        "scope":"Paired development diagnostics. Bootstrap resamples whole questions across both seeds using held-out predictions frozen within each split. Intervals do not include separate future training variability.",
        "fixed_v60":intervals(hit[:,:,1],gen[:,:,1]),
        "readout_only":intervals(hit_after[:,:,1],gen_after[:,:,1]),
        "learned_preroute_only_same_choices":intervals(np.where(picked[:,None],hit[:,:,0],hit[:,:,1]),
                                                      np.where(picked[:,None],gen[:,:,0],gen[:,:,1])),
        "preroute_and_readout":intervals(selected_hit,selected_gen),
        "holdout_route_fallback_questions":[q["id"] for q,p in zip(records,picked,strict=True) if p],
    }
    output = late/"TRANSFER_FEATURE_ABLATION.json"
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if not isinstance(v,list)},indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))

