"""Three scaling laws from the v63 grid. For each stage (model, think cap L) and temperature T:
 law 1: vote accuracy and coverage (pass@k) vs k (k=1..8, averaged over random subsets) with power-law fits;
 law 2: best temperature T* per sample budget k and per token budget;
 law 3: compute frontier over all (stage, T, rule) — fixed-k vote vs adaptive stop (m agreeing votes) — accuracy vs tokens/question.
Answers: boxed, else the forced short answer when present (FORCED=1 default)."""
import json, sys, os, glob, itertools, random, numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.path.expanduser('~/w/grader')); from voc_baseline.grading import grade_answer
Q = {json.loads(l)['id']: json.loads(l) for f in glob.glob(os.path.expanduser('~/w/cohort*.jsonl')) for l in open(f)}
C = {}
def ok(q, a):
    if a is None: return False
    if (q, a) not in C: C[(q, a)] = grade_answer('\\boxed{' + a + '}', Q[q]['answer'], Q[q]['grader']).correct
    return C[(q, a)]
root = sys.argv[1]; out = {}; rng = random.Random(0)
for st in sorted(glob.glob(root + '/*/')):
    stage = os.path.basename(st.rstrip('/'))
    for f in sorted(glob.glob(st + 'samples_T*.jsonl')):
        T = float(f.split('_T')[1][:-6]); S = defaultdict(list); seen = set()
        FF = {}
        ff = st + f"forced_T{f.split('_T')[1][:-6]}.jsonl"
        if os.path.exists(ff):
            for l in open(ff): x = json.loads(l); FF[(x['id'], x['k'])] = (x['forced'], x['forced_tokens'])
        for l in open(f):
            d = json.loads(l)
            if (d['id'], d['k']) in seen: continue
            seen.add((d['id'], d['k']))
            fa, ft = (d.get('forced'), d.get('forced_tokens') or 0) if 'forced' in d else FF.get((d['id'], d['k']), (None, 0))
            ans = d['boxed'] if d['boxed'] is not None else fa
            S[d['id']].append((ans, d['think_tokens'] + d['answer_tokens'] + (ft if d['boxed'] is None else 0), 'forced' in d or (d['id'], d['k']) in FF or d['boxed'] is not None))
        S = {q: v for q, v in S.items() if len(v) >= 8}
        if len(S) < 200: continue
        forced_frac = np.mean([x[2] for v in S.values() for x in v])
        rows = {}
        for k in range(1, 9):
            vk, pk, tk = [], [], []
            for q, ss in S.items():
                for sub in rng.sample(list(itertools.combinations(range(8), k)), min(12, len(list(itertools.combinations(range(8), k))))):
                    xs = [ss[i] for i in sub]; c = Counter(a for a, _, _ in xs if a)
                    pk.append(any(ok(q, a) for a, _, _ in xs)); tk.append(sum(t for _, t, _ in xs))
                    if c:
                        top = max(c.values()); cand = [a for a, n in c.items() if n == top]; vk.append(np.mean([ok(q, a) for a in cand]))
                    else: vk.append(0.)
            rows[k] = dict(vote=float(np.mean(vk)), cover=float(np.mean(pk)), tokens=float(np.mean(tk)))
        ad = {}
        for m in (2, 3):
            acc, tok = [], []
            for q, ss in S.items():
                for perm in range(6):
                    order = list(range(8)); rng.shuffle(order); c = Counter(); used = 0
                    for i in order:
                        used += 1; a = ss[i][0]
                        if a: c[a] += 1
                        if c and max(c.values()) >= m: break
                    tok.append(sum(ss[i][1] for i in order[:used]))
                    if c:
                        top = max(c.values()); cand = [a for a, n in c.items() if n == top]; acc.append(np.mean([ok(q, a) for a in cand]))
                    else: acc.append(0.)
            ad[m] = dict(acc=float(np.mean(acc)), tokens=float(np.mean(tok)))
        ks = np.arange(1, 9); cov = np.array([rows[k]['cover'] for k in ks]); vote = np.array([rows[k]['vote'] for k in ks])
        b, a = np.polyfit(np.log(ks), np.log(1 - cov), 1); bv, av = np.polyfit(np.log(ks), vote, 1)
        out[f'{stage}/T{T}'] = dict(stage=stage, T=T, n=len(S), forced_frac=float(forced_frac), k=rows, adaptive=ad,
                                   fit=dict(cover_coef=float(np.exp(a)), cover_exp=float(-b), vote_a=float(av), vote_b=float(bv)))
        r = out[f'{stage}/T{T}']
        print(f"{stage} T={T} n={len(S)} forced={forced_frac:.2f} | k1 {rows[1]['vote']:.3f}@{rows[1]['tokens']:.0f} k2 {rows[2]['vote']:.3f} k4 {rows[4]['vote']:.3f} k8 {rows[8]['vote']:.3f}@{rows[8]['tokens']:.0f} "
              f"| cover8 {rows[8]['cover']:.3f} | 1-cover≈{np.exp(a):.2f}k^-{-b:.3f} vote≈{av:.3f}+{bv:.3f}lnk | stop2 {ad[2]['acc']:.3f}@{ad[2]['tokens']:.0f} stop3 {ad[3]['acc']:.3f}@{ad[3]['tokens']:.0f}", flush=True)
json.dump(out, open(os.path.expanduser('~/w/v63/LAWS.json'), 'w'), indent=1)
# law 3 frontier
pts = []
for key, r in out.items():
    for k, v in r['k'].items(): pts.append((v['tokens'], v['vote'], f"{key} vote k={k}"))
    for m, v in r['adaptive'].items(): pts.append((v['tokens'], v['acc'], f"{key} stop@{m}"))
pts.sort(); front = []; best = -1
for t, a, name in pts:
    if a > best: front.append((t, a, name)); best = a
print('\nFRONTIER (tokens, acc, policy):')
for t, a, n in front: print(f'  {t:7.0f}  {a:.3f}  {n}')
json.dump(dict(frontier=front), open(os.path.expanduser('~/w/v63/FRONTIER.json'), 'w'), indent=1)
