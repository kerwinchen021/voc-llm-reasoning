"""v70 analysis: does sampled VERIFY (K short answers sampled from the same prefix) help the stop decision?
Inputs: the v68 forced-exit bank (collect_exits.py output: shard_XXX.jsonl/.npy, greedy exit after every answer token) and the v70
sampled-exit data (verify_sample_fast.py output: K sampled exits at every 8th token and at every line end).
For every v70 decision point it builds
  * hidden-state features  : the same 134-dim state as the controller (train_eval.load),
  * sampling features      : share of the majority answer, number of distinct answers, share of valid answers,
                             mean log-prob of the sampled tokens, whether the majority answer equals the greedy exit's answer string,
and reports, with question-level cross-fitting (sha256 'v68-fold/'), the ROC AUC of logistic predictors of
  (a) "the greedy exit at this point is correct" and (b) "the majority of the K samples is correct",
plus the accuracy of the greedy exit vs. the majority vote over all decision points and the mean token cost of the samples.
Usage: python analyze_v70.py BANK_DIR V70_DIR [OUT_JSON]       (run from scripts/, data/ must hold the cohorts)"""
import glob, json, os, sys
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
import train_eval as TE  # noqa: E402


def grade(q, a, cache):
    if a is None:
        return 0.0
    k = (q, a)
    if k not in cache:
        Q = TE.Q[q]; cache[k] = float(TE.grade_answer('\\boxed{' + a + '}', Q['answer'], Q['grader']).correct)
    return cache[k]


def main():
    bank, v70 = sys.argv[1:3]; outp = sys.argv[3] if len(sys.argv) > 3 else None
    rows = {r['key']: r for r in TE.load(bank)}
    gans = {}
    for f in sorted(glob.glob(os.path.join(bank, 'shard_*.jsonl'))):
        for l in open(f):
            b = json.loads(l); gans[(b['panel'], b['id'], int(b['seed']))] = b['ans']
    S = {}
    for f in sorted(glob.glob(os.path.join(v70, 'shard_*.jsonl'))):
        for l in open(f):
            r = json.loads(l); S[(r['panel'], r['id'], int(r['seed']))] = r
    cache = {}; Xh, Xs, yg, ym, qs, cost = [], [], [], [], [], []
    for key, s in S.items():
        if key not in rows:
            continue
        r = rows[key]
        for t, ans, ln, lp in zip(s['pts'], s['s_ans'], s['s_n'], s['s_lp']):
            if t >= r['n']:
                continue
            c = Counter(a for a in ans if a is not None); K = len(ans)
            maj, mc = (c.most_common(1)[0] if c else (None, 0))
            Xh.append(r['X'][t])
            Xs.append([mc / K, len(c), sum(a is not None for a in ans) / K, float(np.mean(lp)),
                       float(maj is not None and maj == gans[key][t])])
            yg.append(r['ok'][t]); ym.append(grade(r['q'], maj, cache)); qs.append(r['q']); cost.append(float(np.sum(ln)))
    Xh, Xs, yg, ym = np.array(Xh), np.array(Xs), np.array(yg), np.array(ym)
    fold = np.array([TE.fold(q) for q in qs])
    res = dict(points=int(len(yg)), rows=int(len(set(qs))), greedy_exit_acc=float(100 * yg.mean()),
               majority_acc=float(100 * ym.mean()), mean_sample_tokens=float(np.mean(cost)), auc={})
    for tname, y in (('greedy_exit_correct', yg), ('majority_correct', ym)):
        for fname, X in (('hidden', Xh), ('sampling', Xs), ('hidden+sampling', np.hstack([Xh, Xs]))):
            p = np.zeros(len(y))
            for f in (0, 1):
                tr, te = fold != f, fold == f
                sc = StandardScaler().fit(X[tr]); idx = np.random.RandomState(0).permutation(int(tr.sum()))[:120000]
                m = LogisticRegression(C=0.05, max_iter=2000).fit(sc.transform(X[tr])[idx], y[tr][idx])
                p[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
            res['auc'][f'{tname}|{fname}'] = float(roc_auc_score(y, p))
    print(json.dumps(res, indent=1))
    if outp:
        json.dump(res, open(outp, 'w'), indent=1)


if __name__ == '__main__':
    main()
