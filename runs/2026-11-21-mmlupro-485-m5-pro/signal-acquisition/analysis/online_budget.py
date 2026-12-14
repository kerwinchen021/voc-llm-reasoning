"""Online budget control for the stop rule: lambda is adjusted batch by batch (8 questions) so that
spent generation tracks TARGET x the predicted full Original70 cost, using only quantities known at
run time (tokens spent so far, the fitted remaining-token model). Fit on one panel, run on the other,
and compare the realised saving with the fixed-lambda transfer."""
import json, sys
import numpy as np
sys.argv = [sys.argv[0]]
import analyze_signals as A
T = A.trajectories('.', ['cohort477.jsonl', 'cohort623.jsonl'])
TARGET = 0.50   # spend at most half of predicted Original70 generation


def run_online(test, models, lam0, eta=0.8, batch=8):
    X, *_ = A.design(test, 'signals')
    g, r = A.gain(models, X)
    idx = A.point_index(test)
    lam, res, spent, est = lam0, [], 0.0, 0.0
    for b in range(0, len(test), batch):
        for j in range(b, min(b + batch, len(test))):
            tr = test[j]; ok, gen, pred_full = tr['final_ok'], tr['total'], tr['total']
            for p, k in zip(tr['points'], idx[j]):
                if g[k] >= -lam * r[k] / 1024:
                    ok, gen = p['stop_ok'], p['stop_gen']; pred_full = p['stop_gen'] + r[k]
                    break
            res.append((ok, gen)); spent += gen; est += pred_full
        ratio = spent / max(est, 1)
        lam *= float(np.exp(eta * (ratio - TARGET) / TARGET))   # spend too much -> raise lambda
        lam = float(np.clip(lam, 1e-5, 50))
    return np.array(res, float), lam


out = {}
for tr_p, te_p in (('mmlupro477', 'tabmwp623'), ('tabmwp623', 'mmlupro477')):
    train = [t for t in T if t['panel'] == tr_p]
    Xtr, ys, ye, rem, _ = A.design(train, 'signals'); models = A.fit(Xtr, ys, ye, rem)
    # lambda0 = training lambda that reaches TARGET saving on the training panel
    lams = list(np.geomspace(1e-4, 20, 60)); gtr, rtr = A.gain(models, Xtr); itr = A.point_index(train)
    base = sum(t['total'] for t in train)
    lam0 = next((l for l in lams if 1 - A.simulate(train, itr, gtr, rtr, l)[:, 1].sum() / base >= TARGET), lams[-1])
    row = {}
    for seed in (103303, 103307):
        test = [t for t in T if t['panel'] == te_p and t['seed'] == seed]
        Xte, *_ = A.design(test, 'signals'); gte, rte = A.gain(models, Xte)
        fixed = A.simulate(test, A.point_index(test), gte, rte, lam0)
        online, lam_end = run_online(test, models, lam0)
        bo = np.array([[t['final_ok'], t['total']] for t in test], float)
        f = lambda s: dict(delta_pp=round(100 * (s[:, 0].sum() - bo[:, 0].sum()) / len(test), 2),
                           saving_pct=round(100 * (1 - s[:, 1].sum() / bo[:, 1].sum()), 2))
        row[str(seed)] = dict(fixed_lambda=f(fixed), online=f(online), lambda0=lam0, lambda_end=round(lam_end, 4))
    out[f'{tr_p}->{te_p}'] = row
print(json.dumps(out, indent=1))
json.dump(out, open('ONLINE_BUDGET.json', 'w'), indent=1)
