"""Learned, per-question compute allocation (offline, on v63 samples + pooled hidden-state probe).
Every question starts with one cheap sample; the probe's p(correct) decides whether to answer now or buy more computation
(a longer-thinking sample, then more samples at higher temperature), and the probe-weighted vote picks the answer.
Compared with fixed strategies built from the same samples. Probe probabilities are out-of-fold (question cross-fit)."""
import pickle, sys, json, numpy as np
from collections import defaultdict, Counter
mo = sys.argv[1]
P = pickle.load(open(f'HPOOL_P_{mo}.pkl', 'rb')); S = pickle.load(open(f'HPOOL_S_{mo}.pkl', 'rb'))
keys = list(S); qs = list(S[keys[0]])
def src(L, T): return (f'{mo}_L{L}', T)
def run(ladder, theta, tau, learned=True):
    acc = tok = esc = 0
    for q in qs:
        used = Counter(); sc = defaultdict(float); votes = Counter(); drawn = []
        for i, (L, T) in enumerate(ladder):
            key = src(L, T); j = used[key]; used[key] += 1
            k, a, t, c = S[key][q][j]; p = P[(key, q, k)]; tok += t; drawn.append((a, c))
            if a: sc[a] += p; votes[a] += 1
            if learned:
                if i == 0 and p >= theta: break
                if i > 0:
                    v = sorted(sc.values(), reverse=True) + [0, 0]
                    if v[0] - v[1] >= tau: break
            else:  # fixed escalation: stop when two answers agree
                if votes and votes.most_common(1)[0][1] >= 2: break
        esc += len(drawn) > 1
        if learned: best = max(sc, key=sc.get) if sc else None
        else: best = votes.most_common(1)[0][0] if votes else None
        acc += next((c for a, c in drawn if a == best), 0) if best else 0
    n = len(qs); return round(100 * acc / n, 2), round(tok / n), round(100 * esc / n, 1)
ladders = {'128>512x': [(128, '0.3'), (512, '0.3')] + [(512, '0.6')] * 7,
           '128>256x': [(128, '0.3'), (256, '0.3')] + [(256, '0.6')] * 7,
           '256>512x': [(256, '0.3'), (512, '0.3')] + [(512, '0.6')] * 7,
           '128x': [(128, '0.3')] + [(128, '0.6')] * 7}
res = {'learned': [], 'fixed_escalation': [], 'fixed_single': [], 'fixed_vote': []}
for name, lad in ladders.items():
    for M in (2, 3, 4, 6, 9):
        for theta in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01):
            for tau in (0.3, 0.6, 1.0, 1.5, 2.5):
                a, t, e = run(lad[:M], theta, tau); res['learned'].append([t, a, e, f'{name} M={M} θ={theta} τ={tau}'])
        a, t, e = run(lad[:M], 0, 0, learned=False); res['fixed_escalation'].append([t, a, e, f'{name} M={M} agree-2'])
for key in keys:
    L = key[0].split('_L')[1]; T = key[1]
    for K in (1, 2, 4, 8):
        acc = tok = 0
        for q in qs:
            ss = S[key][q][:K]; tok += sum(s[2] for s in ss); c = Counter(s[1] for s in ss if s[1])
            if c: top = max(c.values()); acc += np.mean([next(s[3] for s in ss if s[1] == a_) for a_, n_ in c.items() if n_ == top])
        (res['fixed_single'] if K == 1 else res['fixed_vote']).append([round(tok / len(qs)), round(100 * acc / len(qs), 2), 0, f'L{L} T{T} K={K}'])
def frontier(pts):
    f = []; b = -1
    for p in sorted(pts):
        if p[1] > b: b = p[1]; f.append(p)
    return f
fixed = res['fixed_single'] + res['fixed_vote'] + res['fixed_escalation']
F = {'learned': frontier(res['learned']), 'fixed_all': frontier(fixed)}
def at(f, B):
    best = [p for p in f if p[0] <= B]; return best[-1] if best else None
print(mo, 'n=', len(qs))
for B in (400, 600, 800, 1000, 1500, 2000, 3000):
    l = at(F['learned'], B); x = at(F['fixed_all'], B)
    print(f'B<={B}: learned {l[1] if l else "-"}% @{l[0] if l else "-"} (escalated {l[2] if l else "-"}%, {l[3] if l else ""}) | best fixed {x[1] if x else "-"}% @{x[0] if x else "-"} ({x[3] if x else ""})')
json.dump(dict(res=res, frontier=F), open(f'GATED_{mo}.json', 'w'), indent=0, ensure_ascii=False)
