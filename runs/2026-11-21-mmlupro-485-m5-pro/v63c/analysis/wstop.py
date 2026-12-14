"""Offline: adaptive sampling with a learned stop rule. Draw samples one at a time; after each one, weighted score per answer
= sum of cross-fitted p(correct); stop when the leading answer's score minus the runner-up's >= tau (or at K=8).
Compared against majority agree-stop (m=2,3) and fixed-K vote, on (accuracy, mean tokens per question)."""
import sys, os, glob, json, hashlib, numpy as np
from collections import defaultdict, Counter
sys.argv = [sys.argv[0], '/tmp/all']
exec(open('wvote.py').read().split('root = sys.argv[1]')[0])
def pfun(w):
    return lambda s, sub: 1 / (1 + np.exp(-np.array(feats(s, sub), float) @ w))
out = {}
for st in sorted(glob.glob('/tmp/all/*')):
    for f in sorted(glob.glob(st + '/samples_T*.jsonl')):
        T = f.split('_T')[1][:-6]; S = load(st, T)
        if len(S) < 500: continue
        fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in S}
        R = defaultdict(lambda: [0.0, 0.0, 0])
        for fo in (0, 1):
            X, y = [], []
            for q in S:
                if fold[q] != fo:
                    for s in S[q]: X.append(feats(s, S[q])); y.append(ok(q, s['a']))
            P = pfun(fit(X, y))
            for q in (q for q in S if fold[q] == fo):
                ss = S[q]
                def run(rule):
                    for k in range(1, 9):
                        sub = ss[:k]; a = rule(sub, k)
                        if a is not False or k == 8:
                            if a is False or a is None:
                                sc = defaultdict(float)
                                for s in sub:
                                    if s['a']: sc[s['a']] += P(s, sub)
                                a = max(sc, key=sc.get) if sc else None
                            return ok(q, a), sum(s['tok'] for s in sub)
                def wrule(tau, kmin=2):
                    def r(sub, k):
                        if k < kmin: return False
                        sc = defaultdict(float)
                        for s in sub:
                            if s['a']: sc[s['a']] += P(s, sub)
                        v = sorted(sc.values(), reverse=True) + [0, 0]
                        return max(sc, key=sc.get) if v[0] - v[1] >= tau else False
                    return r
                def mrule(m):
                    def r(sub, k):
                        c = Counter(s['a'] for s in sub if s['a'])
                        return c.most_common(1)[0][0] if c and c.most_common(1)[0][1] >= m else False
                    return r
                rules = {f'agree{m}': mrule(m) for m in (2, 3)}
                rules.update({f'wstop{t}': wrule(t) for t in (0.3, 0.5, 0.8, 1.2, 1.6)})
                rules.update({f'wstop{t}k1': wrule(t, 1) for t in (0.5, 0.8)})
                for name, r in rules.items():
                    c, t = run(r); R[name][0] += c; R[name][1] += t; R[name][2] += 1
                for K in (1, 2, 4, 8):
                    sub = ss[:K]; sc = defaultdict(float)
                    for s in sub:
                        if s['a']: sc[s['a']] += P(s, sub)
                    a = max(sc, key=sc.get) if sc else None
                    R[f'wvote{K}'][0] += ok(q, a); R[f'wvote{K}'][1] += sum(s['tok'] for s in sub); R[f'wvote{K}'][2] += 1
        key = f'{os.path.basename(st)}_T{T}'
        out[key] = {n: dict(acc=round(100 * v[0] / v[2], 2), tok=round(v[1] / v[2])) for n, v in R.items()}
        print(key, ' | '.join(f"{n} {d['acc']}@{d['tok']}" for n, d in out[key].items()), flush=True)
json.dump(out, open('WSTOP.json', 'w'), indent=1)
