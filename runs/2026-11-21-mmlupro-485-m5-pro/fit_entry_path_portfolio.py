"""Learn before decoding, using indivisible historical path bills for a fourth action."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.optimize import milp, Bounds, LinearConstraint

import portable_voc
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_prompt_native_live import choose_entry, OPTIONS
from mmlupro_torch_paired_development import inputs
from mmlupro_v60_submitted_audit import read
from probe_prompt_option_margin import PANELS
from route_before_native_checkpoint import dataset
from voc_baseline.grading import grade_answer


def assemble(root):
    prior = dataset(root)
    rows = {(r["id"], r["seed"]): r for group, values in prior.items() if group != "ARC" for r in values}
    _, _, _, weights, _ = inputs(root, portable_voc.MODEL.parent)
    old = root / "mmlu-author-dev-direct-short-fallback"
    receipt = read(old / "AUDIT.json")
    out = defaultdict(list)
    sources = {}
    ledger = {}
    totals = defaultdict(Counter)
    for panel, directory in zip(("old", "fresh"), PANELS, strict=True):
        folder = root / directory
        roster = folder / "cohort.jsonl"
        subjects = {q["id"]: q for q in map(json.loads, roster.read_text().splitlines())}
        manifest_path = folder / "metal/manifest.json"
        manifest = read(manifest_path)
        sources[panel] = dict(manifest=portable_voc.hash_file(manifest_path), roster=portable_voc.hash_file(roster))
        for name, sha in sorted(manifest["receipts"].items()):
            b = checked_batch(folder / "metal/batches" / name, sha)
            seed = b["seed"]
            ids = b["ids"]
            assigned = choose_entry([subjects[k] for k in ids],weights["entry_categories"],weights["folds"]["0"]["entry"])
            if panel == "fresh":
                candidate = b["arms"]["direct_box_fallback"]
                base = candidate["base"]
                added = candidate["fallback"]
            else:
                base = b["arms"]["fusion112"]
                added = None
                if name in receipt["receipts"]:
                    record = checked_batch(old / "batches" / name, receipt["receipts"][name])
                    assert record["source"] == sha and record["seed"] == seed
                    added = record["original"]
            recoveries = {r["problem_id"]: r for r in added["rows"]} if added else {}
            paths = defaultdict(list)
            for k, action, obs in zip(ids, assigned, base["rows"], strict=True):
                assert obs["id"] == k and obs["seed"] == seed and obs["entry_action"] == action
                paths[obs["executed_path"]].append((k, action, obs))
            batch_total = np.zeros(3, dtype=int)
            for path, members in paths.items():
                bill = base["policy_paths"][path]
                count, generated, total = 0, bill["generated"], bill["generated"] + bill["submitted"]
                alternatives = []
                xs = []
                questions = []
                for k, action, obs in members:
                    q = subjects[k]
                    row = rows[k, seed]
                    chk = recoveries.get(k)
                    answer = (chk["raw"].get("answer") or {}).get("text","") if chk else obs["answer"]
                    correct = int(grade_answer(answer, q["answer"], q["grader"]).correct)
                    assert correct == int(chk["correct"] if chk else obs["correct"])
                    if chk:
                        assert action == "blind_112" and chk["seed"] == seed
                        generated += chk["output_tokens"]
                        total += chk["output_tokens"] + chk["input_tokens_submitted"]
                    # Only candidate arms using the two entry reads pay for those reads.
                    menu = row["menu"].copy()
                    menu[2] = [row["original"], row["cg"], row["ct"]]
                    alternatives.append(menu)
                    # Use only question text and pre-decoding route assignments. No letter calls.
                    text = q["question"]
                    xs.append([len(text)/1000, sum(c.isdigit() for c in text)/100,
                               text.count("\n")/20, len(text.split())/160,
                               sum(c in "+-*/=%" for c in text)/10])
                    questions.append(k)
                    count += correct
                group = rows[questions[0], seed]["group"]
                assert all(rows[k, seed]["group"] == group for k in questions)
                fourth = np.array([count, generated, total])
                menu = np.vstack([np.sum(alternatives, axis=0), fourth])
                x = np.r_[np.mean(xs, axis=0), len(members)/8, [action == a for a in OPTIONS]]
                key = f"{panel}/{name.split('-')[0]}/{path}"
                ledger[f"{key}/{seed}"] = dict(ids=questions, correct=count, generated=generated,
                    submitted=total-generated, source=sha, fallback_ids=[k for k in questions if k in recoveries])
                out[group].append(dict(key=key, seed=seed, group=group, ids=questions, x=x, menu=menu))
                totals[group,seed].update(n=len(questions), singles=int(len(questions)==1), units=1)
                batch_total += fourth
            if panel == "fresh":
                assert batch_total.tolist() == [sum(r["correct"] for r in candidate["rows"]),candidate["generated"],
                                                candidate["generated"]+candidate["submitted"]]
            else:
                for j,col in ((1,"generated"),(2,"submitted")):
                    v = batch_total[1] if j==1 else batch_total[2]-batch_total[1]
                    assert v == base[col] + (added[col] if added else 0)
        if panel == "old":
            for seed, recorded in receipt["by_seed"].items():
                all_fourth=sum((r["menu"][3] for rs in out.values() for r in rs if r["seed"]==int(seed)),np.zeros(3,int))
                assert all_fourth.tolist()==[recorded["policy_correct"],recorded["policy_generated"],recorded["policy_total"]]
    sources["old_fallback"] = portable_voc.hash_file(old / "AUDIT.json")
    return out, sources, ledger, {f"{g}/{s}":v for (g,s),v in totals.items()}


def fit(train, test):
    x=np.stack([r["x"] for r in train]);z=np.stack([r["x"] for r in test])
    y=np.stack([(r["menu"][1:,:2]-r["menu"][0,:2])/len(r["ids"]) for r in train])
    y[:,:,1]/=1024
    keys=[r["key"] for r in train]; unique=np.unique(keys)
    preds=[]
    for i in range(5):
        counts=Counter(np.random.default_rng(7327+i).choice(unique,len(unique),replace=True))
        w=np.array([counts[k]*len(r["ids"])/2 for k,r in zip(keys,train)])
        sc=StandardScaler().fit(x,sample_weight=w)
        reg=Ridge(alpha=20).fit(sc.transform(x),y.reshape(len(y),6),sample_weight=w)
        preds.append(reg.predict(sc.transform(z)).reshape(len(z),3,2))
    return np.mean(preds,axis=0)


def measure(rows, choices):
    stats=defaultdict(Counter);actions={}
    for r,a in zip(rows,choices,strict=True):
        assert actions.setdefault(r["key"],int(a))==a
        h,g,t=map(int,r["menu"][a]); ref=r["menu"][2]
        stats[f'{r["group"]}/{r["seed"]}'].update(n=len(r["ids"]),correct=h,gen=g,total=t,
            original=int(ref[0]),original_gen=int(ref[1]),original_total=int(ref[2]))
    return dict(by_seed=stats,actions=actions)


def decide(pred, price):
    return np.c_[np.zeros(len(pred)),pred[:,:,0]-price*pred[:,:,1]].argmax(axis=1)


def bound(rows):
    grouped=defaultdict(dict)
    for r in rows:grouped[r["key"]][r["seed"]]=r
    n=len(grouped);a=4
    matrix=np.zeros((n+4,n*a+1));lo=np.ones(n+4);hi=np.ones(n+4)
    for i in range(n):matrix[i,i*a:(i+1)*a]=1
    for i,seed in enumerate((103303,103307)):
        menu=np.stack([v[seed]["menu"] for v in grouped.values()])
        matrix[n+2*i,:-1]=menu[:,:,0].ravel()
        lo[n+2*i]=1+menu[:,2,0].sum();hi[n+2*i]=np.inf
        matrix[n+2*i+1,:-1]=menu[:,:,1].ravel()
        matrix[n+2*i+1,-1]=-menu[:,2,1].sum()/2
        lo[n+2*i+1]=-np.inf;hi[n+2*i+1]=0
    solution=milp(np.r_[np.zeros(n*a),1],integrality=np.r_[np.ones(n*a),0],
        bounds=Bounds(0,np.r_[np.ones(n*a),np.inf]),constraints=LinearConstraint(matrix,lo,hi),
        options={"mip_rel_gap":0.})
    if solution.status==2:return dict(feasible_accuracy=False)
    assert solution.success,solution.message
    choice=dict(zip(grouped,solution.x[:-1].reshape(n,a).argmax(axis=1),strict=True))
    result=measure(rows,[choice[r["key"]] for r in rows])
    assert all(s["correct"]>s["original"] and 2*s["gen"]<=solution.fun*s["original_gen"]+1e-4
               for s in result["by_seed"].values())
    return dict(fraction_of_half_budget=solution.fun,**result)


def run(root):
    groups,sources,ledger,coverage=assemble(root)
    old,new=groups["fit_old"],groups["fit_fresh"];train=old+new
    test=groups["complement_old"]+groups["complement_fresh"]
    val=np.concatenate([fit(new,old),fit(old,new)])
    prices=(0.,.125,.25,.5,1.,2.,4.)
    scores={p:measure(train,decide(val,p))["by_seed"] for p in prices}
    def rank(p):
        ss=scores[p].values()
        return (-max(max(0,2*s["gen"]/s["original_gen"]-1) for s in ss),
                min((s["correct"]-s["original"])/s["n"] for s in ss),sum(s["correct"] for s in ss))
    price=max(prices,key=rank)
    prediction=fit(train,test)
    result=measure(test,decide(prediction,price))
    constant=measure(test,[3]*len(test))["by_seed"]
    ceilings={g:bound(rs) for g,rs in groups.items() if g.startswith("complement")}
    folder=root/"short-option-rotation-development/mmlu-transfer"
    audit=dict(independent=False,source=sources,entry_source=portable_voc.hash_file(folder/"ENTRY_PORTFOLIO.json"),
        runner=portable_voc.hash_file(Path(__file__)),ledger=ledger,coverage=coverage,price=price,
        validation=scores,test=result,always_fallback=constant,shared_hindsight=ceilings,seconds=None,
        scope="Two historical 96-question rosters, each split into the same 48 training and 48 complementary development questions. Recompute the original text-only entry assignment on each full batch. Each physical path subgroup is an indivisible decision unit. Singleton subgroup bills are exact per-question; other subgroup bills are exact only in aggregate. All options in a subgroup use the same action across both seeds. Costs include only the two entry reads for arms that need them. Old fallback costs join archived base and actual subset fallback. Complement results are branch replay; regrouping and whole-policy wall time require real execution.")
    atomic(folder/"ENTRY_PATH_PORTFOLIO.json",audit)
    print(price,result["by_seed"],constant,coverage,[(g,v.get("fraction_of_half_budget")) for g,v in ceilings.items()])


if __name__=="__main__":run(Path(sys.argv[1]).resolve())
