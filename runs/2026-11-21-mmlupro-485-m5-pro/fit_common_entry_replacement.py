"""Fit a question-only choice of Original70, short, or conditional short repair."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_original_replacement import menu
from mmlupro_blind_option_vectors import atomic
from portable_voc import hash_file
from retrieve_short_action_gains import texts
from train_short_pairwise_ranking import assemble


POLICIES = ("original", "short", "repair")
PRICES = (0., .1, .25, .5, 1., 2., 4.)


def dataset(root):
    stems = texts(root)
    groups = {}
    for group, rows in assemble(root).items():
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["id"]].append(r)
        records = []
        for key, rs in sorted(pairs.items()):
            rs.sort(key=lambda r: r["seed"])
            assert [r["seed"] for r in rs] == [103303, 103307]
            stem = stems[key, rs[0]["seed"]][0]
            assert stem == stems[key, rs[1]["seed"]][0]
            menus = [menu(r) for r in rs]
            values = np.array([[m.get(p,m["short"]) for p in POLICIES] for m in menus])
            records.append(dict(id=key, panel=rs[0]["panel"], stem=stem, values=values))
        groups[group] = records
    return groups


def prediction(train, test):
    assert {r["id"] for r in train}.isdisjoint(r["id"] for r in test)
    corpus = [r["stem"] for r in train + test]
    n = len(train)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3,5), min_df=2, sublinear_tf=True)
    vec.fit(corpus[:n])
    x = vec.transform(corpus).toarray()
    length = np.array([[len(t), len(t.split()), sum(c.isdigit() for c in t)] for t in corpus])
    x = np.column_stack((x, .25*StandardScaler().fit(length[:n]).transform(length)))
    v = np.stack([r["values"][:, :, :2] for r in train])
    delta = v[:, :, 1:] - v[:, :, :1]
    mean = delta.mean(axis=1)
    y = np.dstack((mean[:,:,0], delta[:,:,:,0].min(axis=1), mean[:,:,1]/1024.)).reshape(n, -1)
    predictions = []
    for j in range(5):
        index = np.random.default_rng(7327+j).integers(n,size=n)
        model = Ridge(alpha=2., solver="lsqr", tol=1e-9).fit(x[index], y[index])
        predictions.append(model.predict(x[n:]).reshape(len(test),2,3))
    return np.mean(predictions, axis=0)


def evaluate(rows, estimates, price, conservative):
    score = estimates[:,:,int(conservative)] - price*estimates[:,:,2]
    actions = np.column_stack((np.zeros(len(rows)),score)).argmax(axis=1)
    stats = defaultdict(Counter)
    for r,a in zip(rows,actions,strict=True):
        for i,seed in enumerate((103303,103307)):
            h,g,t = map(int,r["values"][i,a])
            ch,cg,ct = map(int,r["values"][i,0])
            stats[f'{r["panel"]}/{seed}'].update(n=1,correct=h,generated=g,total=t,
                base_correct=ch,base_gen=cg,base_total=ct, **{POLICIES[a]:1})
    return dict(stats=stats, choices={r["id"]:POLICIES[a] for r,a in zip(rows,actions,strict=True)})


def rank(stats):
    ss = list(stats.values())
    return (-max(max(0,2*s["generated"]/s["base_gen"]-1) for s in ss),
            min((s["correct"]-s["base_correct"])/s["n"] for s in ss),
            sum(s["correct"] for s in ss), -sum(s["total"] for s in ss))


def price_diagnostic(rows, pred, conservative):
    # All changes in predicted utility order occur at line intersections.
    gains = np.column_stack((np.zeros(len(rows)), pred[:,:,int(conservative)]))
    costs = np.column_stack((np.zeros(len(rows)), pred[:,:,2]))
    cuts = {0.,4.}
    for a,b in ((0,1),(0,2),(1,2)):
        diff = costs[:,b]-costs[:,a]
        points = (gains[:,b]-gains[:,a])[diff != 0]/diff[diff != 0]
        cuts.update(map(float, points[(points >= 0) & (points <= 4)]))
    cuts = sorted(cuts)
    probes = sorted(set(cuts + [(a+b)/2 for a,b in zip(cuts,cuts[1:])]))
    feasible = []
    for price in probes:
        report = evaluate(rows,pred,price,conservative)["stats"]
        challenge = {k:s for k,s in report.items() if k.startswith("ARC-Challenge/")}
        if all(2*s["generated"] <= s["base_gen"] for s in challenge.values()):
            feasible.append((rank(challenge), price, challenge))
    if not feasible:
        return None
    _, price, best = max(feasible, key=lambda item: item[0])
    return dict(best_price_using_target_labels=price, scores=best, n_prices=len(probes),
                meets_both=all(s["correct"]>s["base_correct"] for s in best.values()))


def run(root):
    groups = dataset(root)
    train = groups["old"]+groups["fresh"]
    held = groups["ARC"]
    tuning = np.concatenate([prediction(groups["fresh"],groups["old"]),
                             prediction(groups["old"],groups["fresh"])])
    pred = prediction(train,held)
    results = {}
    for conservative in (False, True):
        trials = {p:evaluate(train,tuning,p,conservative)["stats"] for p in PRICES}
        best = max(PRICES,key=lambda p: rank(trials[p]))
        results["minimum_seed_gain" if conservative else "mean_seed_gain"] = dict(
            selected_price=best, tuning=trials, selected=evaluate(held,pred,best,conservative),
            fixed_half=evaluate(held,pred,.5,conservative),
            target_label_price_diagnostic=price_diagnostic(held,pred,conservative))
    folder = root/"short-draft-continuation-development"
    atomic(folder/"COMMON_ENTRY_TRANSFER.json",dict(independent=False, train_questions=len(train),
           target_questions=len(held), runner=hash_file(Path(__file__)),
           paired_source=hash_file(folder/"ORIGINAL_REPLACEMENT.json"), results=results, wall_seconds=None,
           scope="One question-only decision across seeds; choose direct original, measured short, or short plus repair only when available. Train only on the two MMLU development groups; tune price by exchanging the groups. Five question-level bagged ridge regressions predict average or worst paired seed accuracy delta and mean generated-cost delta vs direct original. Features are character TF-IDF and lengths of the stem. Ground truth and trajectories are used only as training targets or for replay evaluation. No prompt readout is bought at routing time. Full measured branch accounting with no composed-policy wall measurement."))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
