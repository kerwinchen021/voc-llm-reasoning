import json, sys, numpy as np, itertools
from collections import defaultdict, Counter
sys.path.insert(0, 'grader'); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in ('cohort477.jsonl', 'cohort623.jsonl') for l in open(f)}
S = defaultdict(list)
for l in open('samples.jsonl'):
    d = json.loads(l); S[d['id']].append(d)
X = {}
try:
    X = {json.loads(l)['id']: json.loads(l) for l in open('cross_scores.jsonl')}
except FileNotFoundError: pass
ok = lambda q, a: a is not None and grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct
full = [q for q, v in S.items() if len(v) == 4]
print('questions', len(full))
tok = lambda s: s['think_tokens'] + s['answer_tokens']
for K in (1, 2, 3, 4):
    r = defaultdict(list)
    for q in full:
        ss = sorted(S[q], key=lambda s: s['k'])[:K]
        cor = {s['k']: ok(q, s['boxed'].strip() if s['boxed'] else None) for s in ss}
        r['first'].append(cor[ss[0]['k']]); r['pass@K'].append(any(cor.values())); r['tokens'].append(sum(tok(s) for s in ss))
        votes = Counter(s['boxed'].strip() for s in ss if s['boxed'])
        if votes:
            top = votes.most_common(); best = [a for a, c in top if c == top[0][1]]
            conf = {s['boxed'].strip(): np.mean(s['answer_lp']) for s in ss if s['boxed']}
            a = max(best, key=lambda a: conf[a]); r['vote'].append(ok(q, a))
            r['self-conf'].append(ok(q, max(conf, key=conf.get)))
            if q in X:
                sc = X[q]['scores']
                soft = {a: np.mean([sc[str(s['k'])][a]['mean'] for s in ss]) for a in votes}
                r['soft-vote (reasoning-conditioned)'].append(ok(q, max(soft, key=soft.get)))
        else:
            for k in ('vote', 'self-conf'): r[k].append(False)
            if q in X: r['soft-vote (reasoning-conditioned)'].append(False)
    print(f'K={K} tokens {np.mean(r["tokens"]):.0f} | ' + ' | '.join(f'{k} {np.mean(v):.3f}' for k, v in r.items() if k != 'tokens'))
