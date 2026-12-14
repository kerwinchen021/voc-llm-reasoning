"""Three-level stopping (strict accounting): free state -> short answer (v65 check on the same trace, ~15 tokens) -> full write-up (v67).
At each 32-token point: if p_free >= a: pay a short check (cost close+induce+n_short), read p_short; if p_short >= b: pay the write-up, read
p_paid; if p_paid >= th: stop. End of thinking: write up. Two-trace version with probe-weighted vote as in twolevel.py."""
import sys, json, glob, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location('v7', 'v67/v67_analyze.py'); v7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v7)
mo = sys.argv[1]; T = v7.load(f'v67/res/{mo}/w', f'v67/res/{mo}/p'); keys = sorted(T); qs = sorted({q for q, k in keys})
need = set(keys); CH = {}; meta = json.load(open(f'v65/res/{mo}/meta.json')); CC = meta['close_tokens'] + meta['induce_tokens']
for f in sorted(glob.glob(f'v65/res/{mo}/batches/*.jsonl')):
    H = None
    for l in open(f):
        r = json.loads(l)
        if (r['id'], r['k']) not in need: continue
        if H is None: H = np.load(f[:-6] + '_check.npy')
        CH[(r['id'], r['k'])] = {c['c']: (c, H[c['h']].reshape(-1).astype(np.float32)) for c in r['checks']}
for k in keys:
    t = T[k]; ch = CH.get(k, {}); cs = sorted(ch)
    sh, so, sn = [], [], []
    for c in t['c']:
        j = min(cs, key=lambda x: abs(x - c)) if cs else None
        cc, h = ch[j] if j is not None else (None, np.zeros(2))
        sh.append(h); so.append(v7.ok(k[0], cc['ans']) if cc else 0.0); sn.append(CC + (cc['n'] if cc else 16))
    t['short'] = np.vstack(sh); t['sok'] = np.array(so); t['sn'] = np.array(sn, float)
BUD = [300, 400, 500, 600, 700, 800, 1000, 1200, 1500]
def heads_short(tr, te):
    from sklearn.decomposition import PCA; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    X = np.vstack([T[k]['short'] for k in tr]); y = np.concatenate([T[k]['ok'] for k in tr])   # predict the WRITE-UP's correctness
    sc = StandardScaler().fit(X); pca = PCA(48, random_state=0).fit(sc.transform(X)); lr = LogisticRegression(C=0.1, max_iter=2000).fit(pca.transform(sc.transform(X)), y)
    return {k: lr.predict_proba(pca.transform(sc.transform(T[k]['short'])))[:, 1] for k in tr + te}
def run(t, pf, ps, pp, a, b, th):
    cost = 0.0; trials = []; n = len(t['c'])
    for i in range(n):
        last = i == n - 1
        if not last:
            if pf[i] < a: continue
            cost += t['sn'][i]
            if ps[i] < b: continue
        cost += t['n'][i]; trials.append(i)
        if last or pp[i] >= th: return t['c'][i] + cost, i, trials
rows = []
for f in (0, 1):
    trq = [q for q in qs if v7.fold(q) != f]; teq = [q for q in qs if v7.fold(q) == f]
    tr = [k for k in keys if k[0] in trq]; te = [k for k in keys if k[0] in teq]
    pf, _ = v7.heads(T, tr, te, 'free'); pp, _ = v7.heads(T, tr, te, 'paid'); ps = heads_short(tr, te)
    def ev1(keyset, a, b, th):
        acc = tok = 0.0
        for k in keyset:
            c, i, _ = run(T[k], pf[k], ps[k], pp[k], a, b, th); acc += T[k]['ok'][i]; tok += c
        return acc / len(keyset), tok / len(keyset)
    def ev2(qset, a, b, th, tau):
        acc = tok = 0.0; m = 0
        for q in qset:
            if (q, 0) not in T or (q, 1) not in T: continue
            votes = {}; cost = 0.0
            for kk in (0, 1):
                t = T[(q, kk)]; c, i, trials = run(t, pf[(q, kk)], ps[(q, kk)], pp[(q, kk)], a, b, th); cost += c
                for j in trials:
                    if t['ans'][j] is not None: votes[t['ans'][j]] = votes.get(t['ans'][j], 0) + pp[(q, kk)][j]
                if pp[(q, kk)][i] >= th: break
                s = sorted(votes.values(), reverse=True) + [0, 0]
                if s[0] - s[1] >= tau: break
            best = max(votes, key=votes.get) if votes else None
            acc += v7.ok(q, best); tok += cost; m += 1
        return acc / m, tok / m
    for a in (0.0, 0.2, 0.3, 0.4, 0.5, 1.01):
        for b in (0.2, 0.3, 0.4, 0.5, 0.6, 1.01):
            for th in (0.3, 0.4, 0.5, 0.6, 0.7):
                rows.append(('three-level-1trace', str((a, b, th)), f, *ev1(te, a, b, th), *ev1(tr, a, b, th)))
                for tau in (0.3, 0.6, 1.0):
                    rows.append(('three-level-2trace', str((a, b, th, tau)), f, *ev2(teq, a, b, th, tau), *ev2(trq, a, b, th, tau)))
    print('fold', f, flush=True)
base = json.load(open(f'v67/TWO_{mo}.json'))['rows']
rows += [tuple(r) for r in base]
fam = {}
for r in rows: fam.setdefault(r[0], []).append(r)
nested = {}
for key, rr in fam.items():
    nested[key] = {}
    for B in BUD:
        got = []
        for f in (0, 1):
            c = [r for r in rr if r[2] == f and r[6] <= B]
            if not c: got = None; break
            x = max(c, key=lambda r: r[5]); got.append((x[1], x[3], x[4]))
        if got: nested[key][B] = dict(acc=100 * np.mean([g[1] for g in got]), tok=float(np.mean([g[2] for g in got])), cfg=[g[0] for g in got])
json.dump(dict(nested=nested, rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows]), open(f'v67/THREE_{mo}.json', 'w'), default=float)
for B in BUD:
    print(B, ' | '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" for n in sorted(nested) if B in nested[n] and n in ('fixed','vocs-2trace','two-level-1trace','two-level-2trace','three-level-1trace','three-level-2trace')))
