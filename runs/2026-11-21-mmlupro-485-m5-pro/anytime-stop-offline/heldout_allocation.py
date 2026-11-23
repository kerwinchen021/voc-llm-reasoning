"""Question-held-out test of bucketed VoC allocation (5 folds; both seeds of a question share a fold).
lambda chosen on training folds: max accuracy s.t. generation saving >= TARGET on training folds.
Usage: python3 heldout_allocation.py table485.json c384 c512 [target]"""
import json, sys, hashlib, collections, numpy as np
table, SHORT, LONG = sys.argv[1:4]; TARGET = float(sys.argv[4]) if len(sys.argv) > 4 else 0.52
R = json.load(open(table)); Q = collections.defaultdict(dict)
for r in R: Q[r['id']][r['seed']] = r
S = sorted({r['seed'] for r in R}); ids = sorted(i for i in Q if all(s in Q[i] for s in S))
fold = {i: int(hashlib.sha256(('alloc/' + i).encode()).hexdigest(), 16) % 5 for i in ids}
def bucket(x):
    c = x[SHORT]
    if c['route'] == 'stop': return ('fin', min(c['ntok'] // 75, 2))
    m = c['margin'] or 0
    return ('open', 0 if m < .05 else 1 if m < .12 else 2)
def outcomes(x):
    a, b, o = x[SHORT], x[LONG], x['orig']
    return {'stop': (a['ok'], a['gen']), 'cont': (b['ok'], b['gen']), 'orig': (o['ok'], a['gen'] + o['gen'])}
def fit(qs):
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in qs:
        for s in S:
            x = Q[i][s]
            for k, v in outcomes(x).items(): t[bucket(x)][k].append(v)
    return {b: {k: tuple(np.mean(v, axis=0)) for k, v in d.items()} for b, d in t.items()}
def choose(m, x, lam):
    est = m.get(bucket(x)) or {'cont': (0, 0)}
    return max(est, key=lambda k: est[k][0] - lam * est[k][1])
lams = np.geomspace(1e-5, 1e-2, 60)
res = {s: [] for s in S}   # per question: (policy ok, policy gen, orig ok, orig gen)
for k in range(5):
    tr = [i for i in ids if fold[i] != k]; te = [i for i in ids if fold[i] == k]
    m = fit(tr); og = sum(Q[i][s]['orig']['gen'] for i in tr for s in S); best = None
    for lam in lams:
        c = g = 0
        for i in tr:
            for s in S:
                kk = choose(m, Q[i][s], lam); cc, gg = outcomes(Q[i][s])[kk]; c += cc; g += gg
        if 1 - g / og >= TARGET and (best is None or c > best[1]): best = (lam, c)
    lam = best[0]
    for i in te:
        for s in S:
            x = Q[i][s]; kk = choose(m, x, lam); cc, gg = outcomes(x)[kk]
            res[s].append((cc, gg, x['orig']['ok'], x['orig']['gen']))
out = {}
rng = np.random.default_rng(20261123)
for s in S:
    a = np.array(res[s], float); d = a[:, 0] - a[:, 2]
    boot = rng.integers(len(a), size=(4000, len(a)))
    ci = np.percentile(d[boot].mean(1) * 100, [2.5, 97.5])
    gs = 100 * (1 - a[boot][:, :, 1].sum(1) / a[boot][:, :, 3].sum(1))
    out[str(s)] = dict(n=len(a), correct=int(a[:, 0].sum()), original_correct=int(a[:, 2].sum()),
                       delta_pp=round(float(d.mean() * 100), 2), delta_ci95_pp=[round(float(x), 2) for x in ci],
                       generated_saving_pct=round(float(100 * (1 - a[:, 1].sum() / a[:, 3].sum())), 2),
                       saving_ci95_pct=[round(float(x), 2) for x in np.percentile(gs, [2.5, 97.5])],
                       passes=bool(d.mean() * 100 >= 0.10 and 100 * (1 - a[:, 1].sum() / a[:, 3].sum()) >= 50))
print(table, f'target {TARGET:.2f}', json.dumps(out, indent=0))
json.dump(dict(table=table, short=SHORT, long=LONG, target=TARGET, by_seed=out),
          open(table.replace('table', 'HELDOUT_ALLOC_').replace('.json', f'_t{int(TARGET*100)}.json'), 'w'), indent=1)
