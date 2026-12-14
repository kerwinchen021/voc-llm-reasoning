"""Informed (bucketed VoC) vs same-cost random allocation over {stop at short cap, continue to long cap,
restart Original70}. Thresholds fitted on one seed, evaluated on the other. Usage:
  python3 informed_vs_random.py table477.json c224 c512    |    python3 informed_vs_random.py table485.json c384 c512"""
import json, sys, collections, numpy as np
table, SHORT, LONG = sys.argv[1], sys.argv[2], sys.argv[3]
R = json.load(open(table)); Q = collections.defaultdict(dict)
for r in R: Q[r['id']][r['seed']] = r
S = sorted({r['seed'] for r in R}); ids = sorted(i for i in Q if all(s in Q[i] for s in S))
def bucket(x):
    c = x[SHORT]
    if c['route'] == 'stop': return ('fin', min(c['ntok'] // 75, 2))
    m = c['margin'] or 0
    return ('open', 0 if m < .05 else 1 if m < .12 else 2)
def outcomes(x):
    a, b, o = x[SHORT], x[LONG], x['orig']
    return {'stop': (a['ok'], a['gen']), 'cont': (b['ok'], b['gen']), 'orig': (o['ok'], a['gen'] + o['gen'])}
def fit(seed):
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in ids:
        x = Q[i][seed]
        for k, v in outcomes(x).items(): t[bucket(x)][k].append(v)
    return {b: {k: tuple(np.mean(v, axis=0)) for k, v in d.items()} for b, d in t.items()}
def choose(m, x, lam):
    est = m.get(bucket(x)) or {'cont': (0, 0)}
    return max(est, key=lambda k: est[k][0] - lam * est[k][1])
out = {}
for train, test in [(S[0], S[1]), (S[1], S[0])]:
    m = fit(train); X = [Q[i][test] for i in ids]
    oc = sum(x['orig']['ok'] for x in X); og = sum(x['orig']['gen'] for x in X)
    tot = {k: np.sum([outcomes(x)[k] for x in X], axis=0) for k in ('stop', 'cont', 'orig')}
    rows = []
    for lam in np.geomspace(1e-5, 1e-2, 40):
        picks = [choose(m, x, lam) for x in X]
        c = sum(outcomes(x)[k][0] for x, k in zip(X, picks)); g = sum(outcomes(x)[k][1] for x, k in zip(X, picks))
        best = None
        for lo, hi in (('stop', 'cont'), ('stop', 'orig'), ('cont', 'orig')):
            gl, gh = tot[lo][1], tot[hi][1]
            if gl <= g <= gh and gh > gl:
                w = (g - gl) / (gh - gl); acc = (1 - w) * tot[lo][0] + w * tot[hi][0]
                best = max(best or (-1, ''), (acc, f'{lo}/{hi}'))
        mixed = len(set(picks)) > 1
        rows.append(dict(lam=float(lam), informed=int(c), random=None if best is None else round(float(best[0]), 1),
                         saving=round(100 * (1 - g / og), 2), mixes_actions=mixed, picks=dict(collections.Counter(picks))))
    out[f'{train}->{test}'] = dict(original_correct=int(oc), frontier=rows)
    seen = set()
    for r in rows:
        key = (r['informed'], r['saving'])
        if r['mixes_actions'] and key not in seen and r['random'] is not None:
            seen.add(key); print(train, '->', test, f"save {r['saving']:6.1f}%  informed {r['informed']}  random {r['random']}  orig {oc}  {r['picks']}")
gain = [r['informed'] - r['random'] for v in out.values() for r in v['frontier'] if r['mixes_actions'] and r['random'] is not None]
print('mixing operating points:', len(gain), 'mean informed-random', round(float(np.mean(gain)), 2), 'min', round(float(np.min(gain)), 2))
json.dump(out, open(table.replace('table', 'INFORMED_VS_RANDOM_').replace('.json', '') + '.json', 'w'), indent=1)
