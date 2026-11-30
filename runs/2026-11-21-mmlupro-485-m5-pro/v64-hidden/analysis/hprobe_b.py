"""v64: per-sample correctness from end-of-answer hidden states (layers L/2, 3L/4) vs cheap features; weighted vote & stop.
Cross-fitted over 2 question folds (hash of id); PCA fitted on the training fold only."""
import json, sys, os, glob, hashlib, numpy as np
from collections import defaultdict, Counter
exec(open('wvote.py').read().split('root = sys.argv[1]')[0])
H = '/mnt/user-data/uploads/LLM Generative AI/runs/2026-11-21-mmlupro-485-m5-pro/v64b-hidden/results/out'
def load2(st, T):
    S = defaultdict(list); seen = set(); FF = {}
    ff = f'{st}/forced_T{T}.jsonl'
    if os.path.exists(ff):
        for l in open(ff): x = json.loads(l); FF[(x['id'], x['k'])] = (x['forced'], x['forced_tokens'])
    for l in open(f'{st}/samples_T{T}.jsonl'):
        d = json.loads(l)
        if (d['id'], d['k']) in seen: continue
        seen.add((d['id'], d['k']))
        fa, ft = (d.get('forced'), d.get('forced_tokens') or 0) if 'forced' in d else FF.get((d['id'], d['k']), (None, 0))
        forced = d['boxed'] is None; a = d['boxed'] if not forced else fa
        S[d['id']].append(dict(k=d['k'], a=a, forced=forced, closed=d['closed'], tt=d['think_tokens'], at=d['answer_tokens'], tok=d['think_tokens'] + d['answer_tokens'] + (ft if forced else 0)))
    return {q: sorted(v, key=lambda s: s['k']) for q, v in S.items() if len(v) >= 8}
def auc(p, y):
    p = np.asarray(p); y = np.asarray(y, bool); r = p.argsort().argsort() + 1
    n1 = y.sum(); n0 = len(y) - n1; return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def fitlr(X, y, l2):
    X = np.asarray(X, float); y = np.asarray(y, float); w = np.zeros(X.shape[1])
    for _ in range(600):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); g = X.T @ (p - y) / len(y); g[1:] += l2 * w[1:] / len(y); w -= 0.5 * g
    return w
out = {}
for stage in sys.argv[1:]:
    st = f'/tmp/all/{stage}'
    for T in ('0.3', '0.6', '1.0'):
        hf = f'{H}/{stage}/hidden_T{T}.npy'
        if not os.path.exists(hf) or not os.path.exists(f'{st}/samples_T{T}.jsonl'): continue
        Hd = np.load(hf).astype(np.float32); idx = {(q, k): i for i, (q, k) in enumerate(json.load(open(f'{H}/{stage}/index_T{T}.json')))}
        S = load2(st, T); S = {q: v for q, v in S.items() if all((q, s['k']) in idx for s in v)}
        fold = {q: int(hashlib.sha256(q.encode()).hexdigest(), 16) % 2 for q in S}
        P = {m: {} for m in ('cheap', 'hidden', 'both')}; Y = {}
        for fo in (0, 1):
            tr = [q for q in S if fold[q] != fo]; te = [q for q in S if fold[q] == fo]
            def rows(qs):
                C, R, y, keys = [], [], [], []
                for q in qs:
                    for s in S[q]:
                        C.append(feats(s, S[q])); R.append(Hd[idx[(q, s['k'])]].reshape(-1)); y.append(ok(q, s['a'])); keys.append((q, s['k']))
                return np.array(C, float), np.array(R), np.array(y), keys
            Ctr, Rtr, ytr, _ = rows(tr); Cte, Rte, yte, kte = rows(te)
            mu = Rtr.mean(0); sd = Rtr.std(0) + 1e-3
            Z = (Rtr - mu) / sd; U, s_, Vt = np.linalg.svd(Z[np.random.default_rng(0).choice(len(Z), min(6000, len(Z)), replace=False)], full_matrices=False)
            V = Vt[:32].T; Ptr = Z @ V; Pte = ((Rte - mu) / sd) @ V; ps = Ptr.std(0) + 1e-6; Ptr /= ps; Pte /= ps
            for m, (Xtr, Xte) in {'cheap': (Ctr, Cte), 'hidden': (np.c_[np.ones(len(Ptr)), Ptr], np.c_[np.ones(len(Pte)), Pte]),
                                  'both': (np.c_[Ctr, Ptr], np.c_[Cte, Pte])}.items():
                w = fitlr(Xtr, ytr, 5.0); p = 1 / (1 + np.exp(-np.clip(Xte @ w, -30, 30)))
                for key, pv in zip(kte, p): P[m][key] = pv
            for key, yy in zip(kte, yte): Y[key] = yy
        keys = list(Y)
        for K in (2, 4, 8):
            acc = []
            for q in S:
                c = Counter(x['a'] for x in S[q][:K] if x['a'])
                if not c: acc.append(0); continue
                top = max(c.values()); acc.append(np.mean([ok(q, a) for a, n in c.items() if n == top]))
            Y_vote = round(100 * np.mean(acc), 2); globals().setdefault('VOTES', {})[(stage, T, K)] = Y_vote
        res = {f'vote{K}': VOTES[(stage, T, K)] for K in (2, 4, 8)}
        res.update({f'auc_{m}': round(auc([P[m][k] for k in keys], [Y[k] for k in keys]), 4) for m in P})
        for m in P:
            for K in (2, 4, 8):
                acc = []
                for q in S:
                    sc = defaultdict(float)
                    for s in S[q][:K]:
                        if s['a']: sc[s['a']] += P[m][(q, s['k'])]
                    acc.append(ok(q, max(sc, key=sc.get)) if sc else 0)
                res[f'{m}_wvote{K}'] = round(100 * np.mean(acc), 2)
            for tau in (0.8, 1.2, 1.6, 2.0):
                c = t = 0
                for q in S:
                    ss = S[q]
                    for k in range(2, 9):
                        sc = defaultdict(float)
                        for s in ss[:k]:
                            if s['a']: sc[s['a']] += P[m][(q, s['k'])]
                        v = sorted(sc.values(), reverse=True) + [0, 0]
                        if v[0] - v[1] >= tau or k == 8: break
                    a = max(sc, key=sc.get) if sc else None; c += ok(q, a); t += sum(s['tok'] for s in ss[:k])
                res[f'{m}_stop{tau}'] = f'{100*c/len(S):.2f}@{t/len(S):.0f}'
        key = f'{stage}_T{T}'; out[key] = res; print(key, json.dumps(res), flush=True)
json.dump(out, open('HPROBE_%s.json' % '_'.join(sys.argv[1:]), 'w'), indent=1)
