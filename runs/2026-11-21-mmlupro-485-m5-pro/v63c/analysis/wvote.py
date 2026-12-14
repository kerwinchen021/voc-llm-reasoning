"""Offline: weighted voting with a cross-fitted per-sample correctness model from cheap features (no GPU)."""
import json, sys, os, glob, numpy as np, hashlib
from collections import defaultdict, Counter
sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in glob.glob(os.path.expanduser('~/w/cohort*.jsonl')) for l in open(f)}
C = {}
def ok(q, a):
    if a is None: return False
    if (q, a) not in C: C[(q, a)] = grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct
    return C[(q, a)]
def load(st, T):
    S = defaultdict(list); seen = set(); FF = {}
    ff = f'{st}/forced_T{T}.jsonl'
    if os.path.exists(ff):
        for l in open(ff): x = json.loads(l); FF[(x['id'], x['k'])] = (x['forced'], x['forced_tokens'])
    for l in open(f'{st}/samples_T{T}.jsonl'):
        d = json.loads(l)
        if (d['id'], d['k']) in seen: continue
        seen.add((d['id'], d['k']))
        fa, ft = (d.get('forced'), d.get('forced_tokens') or 0) if 'forced' in d else FF.get((d['id'], d['k']), (None, 0))
        forced = d['boxed'] is None
        a = d['boxed'] if not forced else fa
        S[d['id']].append(dict(a=a, forced=forced, closed=d['closed'], tt=d['think_tokens'], at=d['answer_tokens'], tok=d['think_tokens'] + d['answer_tokens'] + (ft if forced else 0)))
    return {q: v for q, v in S.items() if len(v) >= 8}
def feats(s, ss):
    c = Counter(x['a'] for x in ss if x['a']); n = c.get(s['a'], 0) if s['a'] else 0
    return [1, s['forced'], s['closed'], np.log1p(s['tt']), np.log1p(s['at']), n / len(ss), s['a'] is None]
def fit(X, y, l2=1.0):
    X = np.array(X, float); y = np.array(y, float); w = np.zeros(X.shape[1])
    for _ in range(400):
        p = 1 / (1 + np.exp(-X @ w)); g = X.T @ (p - y) / len(y); g[1:] += l2 * w[1:] / len(y); w -= 1.0 * g
    return w
root = sys.argv[1]
for st in sorted(glob.glob(root + '/*')):
    for f in sorted(glob.glob(st + '/samples_T*.jsonl')):
        T = f.split('_T')[1][:-6]; S = load(st, T)
        if len(S) < 500: continue
        fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in S}
        res = defaultdict(list)
        for fo in (0, 1):
            tr = [q for q in S if fold[q] != fo]; te = [q for q in S if fold[q] == fo]
            X, y = [], []
            for q in tr:
                for s in S[q]: X.append(feats(s, S[q])); y.append(ok(q, s['a']))
            w = fit(X, y)
            for q in te:
                ss = S[q]
                for K in (2, 4, 8):
                    sub = ss[:K]; sc = defaultdict(float); cnt = Counter()
                    for s in sub:
                        if s['a']:
                            p = 1 / (1 + np.exp(-np.array(feats(s, sub), float) @ w)); sc[s['a']] += np.log(p / (1 - p) + 1e-9) * 0 + p; cnt[s['a']] += 1
                    if not sc: res[f'vote{K}'].append(0); res[f'wvote{K}'].append(0); continue
                    top = max(cnt.values()); cand = [a for a, n in cnt.items() if n == top]
                    res[f'vote{K}'].append(np.mean([ok(q, a) for a in cand]))
                    res[f'wvote{K}'].append(ok(q, max(sc, key=sc.get)))
        print(os.path.basename(st), 'T', T, ' '.join(f'{k} {np.mean(v)*100:.1f}' for k, v in sorted(res.items())), flush=True)
