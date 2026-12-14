"""Within-panel 5-fold question-held-out frontier: archived vs signals features, plus random-stop
baseline, accuracy delta (pp) vs Original70 interpolated at fixed generation savings."""
import hashlib, json, sys
import numpy as np
sys.argv = [sys.argv[0]]
import analyze_signals as A
trajs = A.trajectories('.', ['cohort477.jsonl', 'cohort623.jsonl'])
lams = [0.0] + list(np.geomspace(1e-4, 20, 50))
fold = lambda t: int(hashlib.sha256(('cv/' + t['id']).encode()).hexdigest(), 16) % 5
out = {}
for panel in ('mmlupro477', 'tabmwp623'):
    P = [t for t in trajs if t['panel'] == panel]
    res = {}
    for kind in ('archived', 'signals'):
        sims = {l: [None] * len(P) for l in lams}
        for k in range(5):
            tr = [t for t in P if fold(t) != k]; te_idx = [i for i, t in enumerate(P) if fold(t) == k]
            te = [P[i] for i in te_idx]
            curve, _, _ = A.frontier(tr, te, kind, lams)
            for l, sim in curve:
                for j, i in enumerate(te_idx): sims[l][i] = sim[j]
        res[kind] = {l: np.array(v) for l, v in sims.items()}
    rng = np.random.default_rng(1)
    table = {}
    for seed in (103303, 103307):
        ix = [i for i, t in enumerate(P) if t['seed'] == seed]
        base = np.array([[P[i]['final_ok'], P[i]['total']] for i in ix], float)
        pts = {}
        for kind, sims in res.items():
            pts[kind] = sorted(((100 * (1 - s[ix, 1].sum() / base[:, 1].sum()), 100 * (s[ix, 0].sum() - base[:, 0].sum()) / len(ix)) for s in sims.values()))
        sub = [P[i] for i in ix]
        rnd = []
        for q in np.linspace(0, 0.6, 25):
            s = np.mean([A.simulate_random(sub, q, rng) for _ in range(40)], axis=0)
            rnd.append((100 * (1 - s[:, 1].sum() / base[:, 1].sum()), 100 * (s[:, 0].sum() - base[:, 0].sum()) / len(ix)))
        pts['random'] = sorted(rnd)
        def at(curve, sv):
            xs, ys = zip(*curve); 
            if sv > max(xs) or sv < min(xs): return None
            # best accuracy achievable at >= sv saving (upper envelope)
            return round(max(y for x, y in curve if x >= sv), 2)
        table[str(seed)] = {f'save>={sv}%': {k: at(c, sv) for k, c in pts.items()} for sv in (20, 30, 40, 50, 55)}
    out[panel] = table
print(json.dumps(out, indent=1))
json.dump(out, open('FRONTIER_CV.json', 'w'), indent=1)
