"""Choose between two already paid numeric answers using their cross-option evidence."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from decompose_continuation_gain import chance, conditionals, gain
from fit_first_state_evidence import features
from fit_phase2_repair_policy import decide, partition, row
from fit_short_repair_value import fit, predict
from mmlupro_blind_option_vectors import atomic
from mmlupro_initial_cap_checkpoint import checked_batch
from mmlupro_route_confirmation import options
from mmlupro_v60_submitted_audit import read
from portable_voc import hash_file
from probe_prompt_option_margin import PANELS
from run_short_draft_repair import prepare


def observation(q, panel, first, second, control):
    r = row(q, panel, first, second, control)
    r.update(disagree=False, post=None, first_value=first["value"])
    if second is None or first["value"] == second["value"]:
        return r
    offered = options(q["question"])
    i,j = offered.index(first["value"]),offered.index(second["value"])
    cols = []
    for draw in (first,second):
        ro = draw["readout"]
        if ro:
            scores = np.asarray(ro["scores"])
            assert len(scores) == len(offered) and offered[ro["choice"]] == draw["value"]
            contrast = scores[j]-scores[i]
        else:
            contrast = 0.
        evidence = features(q["question"],draw["draft"],offered)
        cols.extend([ro is None, contrast, *(evidence[j]-evidence[i])])
    r.update(disagree=True,post=np.array(cols),repair_value=second["value"])
    return r


def load_rows(root):
    stages, hashes = prepare(root)
    rep = root/"first-short-repair-development"
    parent = read(rep/"AUDIT.json")
    more = root/"same-draft-repair-repeats-development"
    repeat = read(more/"AUDIT.json")
    assert checked_batch(more/"REGISTRATION.json",repeat["registration"])["previous"] == hash_file(rep/"AUDIT.json")
    sets = defaultdict(list)
    trials = defaultdict(list)
    for group,batches in stages.items():
        for file,items in batches.items():
            rel = f"{group}/{file}"
            original_hash = parent["receipts"][group][file]
            variants = [checked_batch(rep/rel,original_hash)]
            if group.startswith("ARC"):
                for j,h in enumerate(repeat["receipts"][rel],1):
                    b = checked_batch(more/group/(Path(file).stem+f"-r{j}.json"),h)
                    assert b["original_sha"] == original_hash and b["registration"] == repeat["registration"]
                    variants.append(b)
            for j,b in enumerate(variants):
                for (q,first,c),entry in zip(items,b["rows"],strict=True):
                    assert (q["id"],c["seed"],first["value"]) == (entry["id"],entry["seed"],entry["first"])
                    r = observation(q,group,first,entry["repair"],c)
                    if group.startswith("ARC"):
                        trials[j].append(r)
                    elif j == 0:
                        sets[group].append(r)
    extra = root/"additional-short-repair-development"
    audit = read(extra/"AUDIT.json")
    reg = checked_batch(extra/"REGISTRATION.json",audit["registration"])
    for name,base in zip(("old","fresh"),PANELS,strict=True):
        roster = root/base/"cohort.jsonl"
        assert hash_file(roster) == reg["parents"][name]["roster"]
        bank = {p["id"]:p for p in map(json.loads,roster.read_text().splitlines())}
        for rel,h in audit["receipts"].items():
            group,file = rel.split("/")
            if group != name:
                continue
            b = checked_batch(extra/rel,h)
            controls = checked_batch(root/base/"metal"/"batches"/file,b["base"])["arms"]["original70"]["rows"]
            for qid,d,e,c in zip(b["ids"],b["draws"],b["fixes"]["rows"],controls,strict=True):
                assert qid == e["id"] == d["id"] == c["problem_id"] and e["seed"] == c["seed"] and e["first"] == d["value"]
                sets[group].append(observation(bank[qid],group,d,e["repair"],c))
    train = sets["old"] + sets["fresh"]
    assert len(set(r["id"] for r in train)) == 96 and len(train) == 192
    keys = [(r["id"],r["seed"]) for r in trials[0]]
    assert len(keys) == len(set(keys)) == 60 and len(trials) == 4
    assert all(keys == [(r["id"],r["seed"]) for r in rs] for rs in trials.values())
    assert {r["id"] for r in train}.isdisjoint(k for k,_ in keys)
    return train,trials,dict(**hashes,repair=hash_file(rep/"AUDIT.json"),repeat=hash_file(more/"AUDIT.json"),
                             additional=hash_file(extra/"AUDIT.json"))


def terminal(train):
    # Uninformative ties cannot improve or spoil the retained answer.
    rows = [r for r in train if r["disagree"] and r["v"][1,0] != r["v"][0,0]]
    x = np.stack([r["post"] for r in rows])
    y = [r["v"][1,0] for r in rows]
    scaler = StandardScaler().fit(x)
    head = LogisticRegression(C=.1,max_iter=500).fit(scaler.transform(x),y)
    return scaler,head


def use_repair(r,kind,model):
    if not r["disagree"] or kind == "adopt":
        return True
    x = r["post"]
    if kind == "pooled_odds":
        # A direct box has no second option vector. Trust that explicit repair.
        return bool(x[8] or x[1] + x[9] > 0)
    scale,head = model
    return bool(head.decision_function(scale.transform(x[None,:]))[0] > 0)


def retained(rows,kind,head):
    out = []
    for r in rows:
        use = use_repair(r,kind,head)
        v = r["v"].copy()
        if not use:
            v[1,0] = v[0,0]
        out.append(dict(r,v=v,adopt=use))
    return out


def train_gate(train,kind):
    folds = partition(train,4,"pairwise-repair-retention")
    labels = []
    for f in sorted(set(folds)):
        source = [r for r,j in zip(train,folds) if j != f]
        held = [r for r,j in zip(train,folds) if j == f]
        assert {r["id"] for r in source}.isdisjoint(r["id"] for r in held)
        labels.extend(retained(held,kind,terminal(source)))
    return labels


def action_gate(train,test):
    base = predict(test,fit(train))
    eligible = [r for r in train if r["allowed"]]
    x = np.stack([r["x"] for r in eligible])
    z = np.stack([r["x"] for r in test])
    h = np.array([r["v"][0,0] for r in eligible])
    y = np.stack([r["v"][1,:2]-r["v"][0,:2] for r in eligible])
    fix,spoil = conditionals(x,y,h,z)
    correct = chance(x,h,z)
    base[:,0,0] = gain(correct,fix,spoil)
    return decide(test,base,.5), np.column_stack((correct,fix,spoil))


def summary(rows,actions,probs):
    out = defaultdict(Counter)
    for r,a,(p,fix,spoil) in zip(rows,actions,probs,strict=True):
        s = out[f'{r["panel"]}/{r["seed"]}']
        h,g,t = map(int,r["v"][a]); ch,cg,ct = map(int,r["control"])
        first = int(r["v"][0,0])
        s.update(n=1,correct=h,gen=g,total=t,control_correct=ch,control_gen=cg,control_total=ct,
            accept=int(a==0),repair=int(a==1),restart=int(a==2),
            repair_fixes=int(a==1 and h>first),repair_spoils=int(a==1 and h<first),
            disagree_after_repair=int(a==1 and r["disagree"]),
            kept_first_on_disagreement=int(a==1 and r["disagree"] and not r["adopt"]))
        if r["allowed"]:
            key = "spoil" if first else "fix"
            event = abs(int(r["v"][1,0])-first)
            s[key+"_states"] += 1
            s[key+"_events"] += event
            s[key+"_expected"] += spoil if first else fix
    return out


def run(root):
    train,trials,sources = load_rows(root)
    full = terminal(train)
    results = {}
    for kind in ("adopt","pooled_odds","learned_pair"):
        training = train_gate(train,kind)
        (actions,_),probs = action_gate(training,trials[0])
        report = {}
        for gate,act in (("eligible",np.array([int(r["allowed"]) for r in trials[0]])),("after_first_draft",actions)):
            draws = []
            for j in range(4):
                obs = retained(trials[j],kind,full)
                draws.append(summary(obs,act,probs))
            mean = {key:{m:sum(d[key][m] for d in draws)/4 for m in set().union(*(d[key] for d in draws))}
                    for key in draws[0]}
            report[gate] = dict(draws=draws,mean=mean)
        results[kind] = report
    dest = root/"same-draft-repair-repeats-development"/"PAIR_EVIDENCE.json"
    atomic(dest,dict(independent=False,runner=hash_file(Path(__file__)),sources=sources,
        train_states=len(train),informative_training_disagreements=sum(int(r["disagree"] and r["v"][0,0]!=r["v"][1,0]) for r in train),
        test_questions=30, draw_count=4, wall_seconds=None, results=results,
        scope="96 MMLU questions train both stages. ARC development 23 Challenge plus 7 Easy, two fixed parent seeds, four repair continuations of each eligible state. Terminal decision can only retain an already paid answer. Price .5 per 1024 generated. Post-first gate estimates conditional repairs and spoils from four-fold out-of-question training labels. Same purchase decisions before any repair observation for all four realizations. One full repair bill per purchase, even when rejected. Replays have no composed wall time."))
    for kind,v in results.items():
        for gate,r in v.items():
            print(kind,gate,[(k,s["correct"],s["gen"]) for k,s in r["mean"].items() if "Challenge" in k])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
