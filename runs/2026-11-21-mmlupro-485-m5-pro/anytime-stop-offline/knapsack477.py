"""Bucketed VoC-density allocation after observing the 224-token state; fit on one seed, apply to the other."""
import json, collections, numpy as np
R = json.load(open('table477.json'))
Q = collections.defaultdict(dict)
for r in R: Q[r['id']][r['seed']] = r
S = [103303, 103307]; ids = sorted(Q)

def bucket(x):
    c = x['c224']
    if c['route'] == 'stop': return ('fin', min(c['ntok'] // 75, 2))
    m = c['margin'] or 0
    return ('open', 0 if m < .05 else 1 if m < .12 else 2)

def outcomes(x):
    """(correct, generated) for stop@224, continue->512 (nested), restart Original70 after paying 224."""
    a, b, o = x['c224'], x['c512'], x['orig']
    return {'stop': (a['ok'], a['gen']), 'cont': (b['ok'], b['gen']), 'orig': (o['ok'], a['gen'] + o['gen'])}

def fit(seed):
    tab = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in ids:
        x = Q[i][seed]
        for k, (c, g) in outcomes(x).items(): tab[bucket(x)][k].append((c, g))
    return {b: {k: (np.mean([c for c, _ in v]), np.mean([g for _, g in v])) for k, v in d.items()} for b, d in tab.items()}

def choose(model, x, lam):
    est = model.get(bucket(x))
    if est is None: return 'cont'
    return max(est, key=lambda k: est[k][0] - lam * est[k][1])

def run(model, seed, lam):
    c = g = 0; cnt = collections.Counter()
    for i in ids:
        x = Q[i][seed]; k = choose(model, x, lam); cnt[k] += 1
        cc, gg = outcomes(x)[k]; c += cc; g += gg
    oc = sum(Q[i][seed]['orig']['ok'] for i in ids); og = sum(Q[i][seed]['orig']['gen'] for i in ids)
    return c, oc, 100 * (c - oc) / len(ids), 100 * (1 - g / og), dict(cnt)

for train, test in [(S[0], S[1]), (S[1], S[0])]:
    m = fit(train)
    # lambda chosen on training seed: largest accuracy subject to >= 55% generation saving (5-point margin)
    best = None
    for lam in np.geomspace(1e-5, 1e-2, 80):
        c, oc, dpp, sav, _ = run(m, train, lam)
        if sav >= 55 and (best is None or c > best[1]): best = (lam, c)
    lam = best[0]
    print('train', train, 'lam %.2e' % lam, 'train', run(m, train, lam)[:4], '-> test', test, run(m, test, lam))
