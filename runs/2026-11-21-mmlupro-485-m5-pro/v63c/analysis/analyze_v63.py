"""v63 analysis: per stage (model, think cap L) and temperature T, accuracy and generated tokens of
first sample, majority vote over K, adaptive stopping (stop when an answer reaches m votes), reasoning-conditioned soft vote,
and pass@K; then the compute frontier across (L, T, K, rule)."""
import json, sys, glob, os, numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
root = sys.argv[1]
Q = {json.loads(l)['id']: json.loads(l) for f in glob.glob(os.path.expanduser('~/w/cohort*.jsonl')) for l in open(f)}
def ok(q, a): return a is not None and grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct
rows = []
for st in sorted(glob.glob(f'{root}/*/')):
    stage = os.path.basename(st.rstrip('/'))
    for f in sorted(glob.glob(st + 'samples_T*.jsonl')):
        T = float(f.split('_T')[1][:-6]); S = defaultdict(list)
        seen = set()
        for l in open(f):
            d = json.loads(l)
            if (d['id'], d['k']) in seen: continue   # dedupe: 11-28 17:40-18:15 two samplers wrote the same files
            seen.add((d['id'], d['k']))
            if os.environ.get('FORCED') and d.get('boxed') is None and d.get('forced'): d['boxed'] = d['forced']
            if os.environ.get('FORCED'): d['answer_tokens'] += d.get('forced_tokens', 0) or 0
            S[d['id']].append(d)
        X = {}
        cf = st + f'cross_T{T}.jsonl'
        if os.path.exists(cf): X = {json.loads(l)['id']: json.loads(l) for l in open(cf)}
        full = [q for q, v in S.items() if len(v) >= 8]
        if not full: continue
        cache = {}
        def c(q, a):
            if (q, a) not in cache: cache[(q, a)] = ok(q, a)
            return cache[(q, a)]
        for K in (1, 2, 4, 8):
            R = defaultdict(list)
            for q in full:
                ss = sorted(S[q], key=lambda s: s['k'])[:K]; tok = [s['think_tokens'] + s['answer_tokens'] for s in ss]
                R['tokens'].append(sum(tok)); R['first'].append(c(q, ss[0]['boxed'])); R['pass'].append(any(c(q, s['boxed']) for s in ss))
                v = Counter(s['boxed'] for s in ss if s['boxed'])
                R['vote'].append(c(q, v.most_common(1)[0][0]) if v else False)
                # adaptive: stop when some answer has 2 votes (or K reached)
                cnt = Counter(); used = 0
                for s in ss:
                    used += 1
                    if s['boxed']: cnt[s['boxed']] += 1
                    if cnt and cnt.most_common(1)[0][1] >= 2: break
                R['adapt_tokens'].append(sum(tok[:used])); R['adapt'].append(c(q, cnt.most_common(1)[0][0]) if cnt else False)
                if q in X and not v: R['soft'].append(False)
                if q in X and v:
                    sc = X[q]['scores']; soft = {a: np.mean([sc[str(s['k'])][a]['mean'] for s in ss if str(s['k']) in sc and a in sc[str(s['k'])]]) for a in v}
                    R['soft'].append(c(q, max(soft, key=soft.get)))
            rows.append(dict(stage=stage, T=T, K=K, n=len(full), **{k: float(np.mean(v)) for k, v in R.items()}))
for r in rows:
    print(f"{r['stage']:8s} T={r['T']:.1f} K={r['K']} n={r['n']} tok {r['tokens']:.0f} | first {r['first']:.3f} vote {r['vote']:.3f} "
          f"adapt {r['adapt']:.3f}@{r['adapt_tokens']:.0f} soft {r.get('soft', float('nan')):.3f} pass {r['pass']:.3f}")
json.dump(rows, open('V63_TABLE.json', 'w'), indent=1)
