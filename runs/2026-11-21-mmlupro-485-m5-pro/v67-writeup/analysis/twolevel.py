"""Two-level stopping on v67 (strict accounting: every trial write-up that is actually generated counts).
At each 32-token point i of a trajectory: if p_free_i >= alpha (cheap, free state) -> trial write-up (cost n_i),
read p_paid_i; if p_paid_i >= theta -> stop and keep it. Otherwise keep thinking. At the end of thinking: write up (or keep the
trial if made there). Variants: also always trial at fixed points (every m-th point). Two-trace extension: if trace A ends
without a confident stop, continue with trace B (T=0.6) under the same rule, final answer = probe-weighted vote of kept/trial answers.
Nested: choose (alpha, theta, ...) per budget on one half, score on the other."""
import sys, json, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location('v7', 'v67/v67_analyze.py'); v7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v7)
mo = sys.argv[1]; T = v7.load(f'v67/res/{mo}/w', f'v67/res/{mo}/p'); keys = sorted(T); qs = sorted({q for q, k in keys})
BUD = [300, 400, 500, 600, 700, 800, 1000, 1200, 1500]
def run_traj(t, pf, pp, alpha, theta, every):
    cost, trials = 0.0, []
    n = len(t['c'])
    for i in range(n):
        last = i == n - 1
        if last or pf[i] >= alpha or (every and (i + 1) % every == 0):
            cost += t['n'][i]; trials.append(i)
            if last or pp[i] >= theta:
                return t['c'][i] + cost, i, trials
    return t['c'][-1] + cost, n - 1, trials
rows = []
for f in (0, 1):
    trq = [q for q in qs if v7.fold(q) != f]; teq = [q for q in qs if v7.fold(q) == f]
    tr = [k for k in keys if k[0] in trq]; te = [k for k in keys if k[0] in teq]
    pf, _ = v7.heads(T, tr, te, 'free'); pp, _ = v7.heads(T, tr, te, 'paid')
    def ev1(keyset, a, th, ev):
        acc = tok = 0.0
        for k in keyset:
            c, i, _ = run_traj(T[k], pf[k], pp[k], a, th, ev); acc += T[k]['ok'][i]; tok += c
        return acc / len(keyset), tok / len(keyset)
    def ev2(qset, a, th, ev, tau):
        acc = tok = 0.0; m = 0
        for q in qset:
            if (q, 0) not in T or (q, 1) not in T: continue
            votes = {}; cost = 0.0
            for kk in (0, 1):
                t = T[(q, kk)]; c, i, trials = run_traj(t, pf[(q, kk)], pp[(q, kk)], a, th, ev); cost += c
                for j in trials:
                    if t['ans'][j] is not None: votes[t['ans'][j]] = votes.get(t['ans'][j], 0) + pp[(q, kk)][j]
                if pp[(q, kk)][i] >= th: break
                s = sorted(votes.values(), reverse=True) + [0, 0]
                if s[0] - s[1] >= tau: break
            best = max(votes, key=votes.get) if votes else None
            acc += v7.ok(q, best); tok += cost; m += 1
        return acc / m, tok / m
    for a in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01):
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            for ev in (0, 4, 8):
                rows.append(('two-level-1trace', str((a, th, ev)), f, *ev1(te, a, th, ev), *ev1(tr, a, th, ev)))
                for tau in (0.3, 0.6, 1.0):
                    rows.append(('two-level-2trace', str((a, th, ev, tau)), f, *ev2(teq, a, th, ev, tau), *ev2(trq, a, th, ev, tau)))
    print('fold', f, flush=True)
base = json.load(open(f'v67/V67_{mo}.json'))['rows']
rows += [tuple(r) for r in base if r[0] in ('fixed', 'vocs-2trace', 'paid-stop-strict', 'free-Q-greedy')]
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
            b = max(c, key=lambda r: r[5]); got.append((b[1], b[3], b[4]))
        if got: nested[key][B] = dict(acc=100 * np.mean([g[1] for g in got]), tok=float(np.mean([g[2] for g in got])), cfg=[g[0] for g in got])
json.dump(dict(nested=nested, rows=[[x if not isinstance(x, np.floating) else float(x) for x in r] for r in rows]), open(f'v67/TWO_{mo}.json', 'w'), default=float)
for B in BUD:
    print(B, ' | '.join(f"{n}={nested[n][B]['acc']:.1f}@{nested[n][B]['tok']:.0f}" for n in sorted(nested) if B in nested[n]))
