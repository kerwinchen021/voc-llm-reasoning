"""On archived MMLU-Pro 477 (two seeds): bucketed VoC allocation vs uninformed random allocation
over the same three actions (stop@224, continue->512, restart Original70) at matched generation."""
import json, collections, numpy as np
exec(open('knapsack477.py').read().split("for train, test in")[0])   # reuse bucket/outcomes/fit/run
rng = np.random.default_rng(20261123)
ACTS = ['stop', 'cont', 'orig']
def run_policy(seed, chooser):
    c = g = 0
    for i in ids:
        x = Q[i][seed]; k = chooser(x); cc, gg = outcomes(x)[k]; c += cc; g += gg
    return c, g
out = {}
for train, test in [(S[0], S[1]), (S[1], S[0])]:
    m = fit(train)
    oc = sum(Q[i][test]['orig']['ok'] for i in ids); og = sum(Q[i][test]['orig']['gen'] for i in ids)
    rows = []
    for lam in np.geomspace(1e-5, 1e-2, 25):
        c, g = run_policy(test, lambda x: choose(m, x, lam))
        # random mixture over the three actions with the same expected generation: fit weights by
        # mixing 'stop' with the costlier of (cont, orig) that brackets the target
        best = None
        for hi in ('cont', 'orig'):
            gs = sum(outcomes(Q[i][test])['stop'][1] for i in ids); gh = sum(outcomes(Q[i][test])[hi][1] for i in ids)
            if not gs <= g <= gh: continue
            w = (g - gs) / (gh - gs)
            cs = sum(outcomes(Q[i][test])['stop'][0] for i in ids); ch = sum(outcomes(Q[i][test])[hi][0] for i in ids)
            acc = (1 - w) * cs + w * ch
            best = max(best or (-1, None), (acc, hi))
        rows.append(dict(lam=float(lam), voc_correct=c, saving=100*(1-g/og), random_expected_correct=None if best is None else round(best[0],1), random_mix=None if best is None else best[1]))
    out[f'{train}->{test}'] = dict(original_correct=oc, frontier=rows)
    for r in rows[::4]:
        print(train, '->', test, f"save {r['saving']:.1f}%  VoC {r['voc_correct']}  random {r['random_expected_correct']}  (orig {oc})")
json.dump(out, open('RANDOM_VS_VOC_477.json', 'w'), indent=1)
