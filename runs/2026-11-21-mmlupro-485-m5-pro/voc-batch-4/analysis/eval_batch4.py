"""Score voc-batch-4 (RTX 4090) per SWAP_PLAN.md: (A) v60 caps vs Original70-4090, (B) frozen swap2 rule.
Usage: python3 eval_batch4.py [--out ../results/out] [--o70 ../../o70-4090-a/results/out ../../o70-4090-b/results/out]"""
import argparse, glob, json, re, hashlib, random
from collections import defaultdict
T_FROZEN = -0.2960497596153846   # SWAP_SELECTION_5090.json pick p64_c416|q0.02
def norm(a):
    if not a: return None
    m = re.search(r'\\boxed\s*\{(.*)\}', a, re.S); s = (m.group(1) if m else a).strip().replace(' ', '').replace('$', '').replace(',', '')
    try: return str(round(float(s), 6))
    except Exception: return s
def holdout(q): return int(hashlib.sha256(("voc-matrix-holdout/" + q).encode()).hexdigest(), 16) % 5 == 0
def load_v(out, variant):
    V = {}
    for f in glob.glob(f'{out}/batches/{variant}/*/*.json'):
        b = json.load(open(f))
        for r in b['arm']['rows']:
            lp = (b['signals'].get(r['id'], {}).get('answer') or {}).get('lp') or []
            V[(b['panel'], r['id'], r['seed'])] = dict(pred=norm(r['accepted']), correct=bool(r['correct']), cost=r['output_tokens'],
                                                      mlp=sum(lp) / len(lp) if lp else -99.0)
    return V
def load_o70(dirs):
    O = {}
    for d in dirs:
        for f in glob.glob(f'{d}/batches/*/*.json'):
            b = json.load(open(f))
            for r in b['arms']['original70']['rows']:
                O[(b['panel'], r['problem_id'], r['seed'])] = dict(correct=bool(r['correct']), cost=r['full_generated_tokens'])
    return O
def cells_of(choice, O, keys):
    res = defaultdict(lambda: [0, 0, 0, 0, 0]); byq = defaultdict(list)
    for k in keys:
        ok, cost = choice[k]; o = O[k]; c = res[(k[0], k[2])]
        c[0] += 1; c[1] += ok; c[2] += o['correct']; c[3] += cost; c[4] += o['cost']; byq[(k[0], k[1])].append(ok - o['correct'])
    cells = {f'{p}/{s}': dict(delta=100 * (v[1] - v[2]) / v[0], save=100 * (1 - v[3] / v[4]), n=v[0]) for (p, s), v in sorted(res.items())}
    for c in cells.values(): c['pass'] = c['delta'] >= 0.10 and c['save'] >= 50
    tot = [sum(v[i] for v in res.values()) for i in range(5)]
    qs = list(byq); rng = random.Random(0); boots = []
    for _ in range(1000):
        s = n = 0
        for q in (rng.choice(qs) for _ in qs): s += sum(byq[q]); n += len(byq[q])
        boots.append(100 * s / n)
    boots.sort()
    return dict(delta=100 * (tot[1] - tot[2]) / tot[0], save=100 * (1 - tot[3] / tot[4]), ci=[boots[25], boots[974]],
                passed=sum(c['pass'] for c in cells.values()), total=len(cells), worst=min(c['delta'] for c in cells.values()),
                minsave=min(c['save'] for c in cells.values()), cells=cells)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', nargs='+', default=['../results/out'])
    ap.add_argument('--o70', nargs='+', default=['../../o70-4090-a/results/out', '../../o70-4090-b/results/out'])
    ap.add_argument('--json', default='BATCH4_SCORES.json'); a = ap.parse_args()
    O = load_o70(a.o70); report = {}
    for variant in ('p64_c416', 'p64_c448', 'p64_c512'):
        V = {}
        for o in a.out: V.update(load_v(o, variant))
        keys = sorted(k for k in V if k in O)
        if not keys: continue
        seeds = sorted({k[2] for k in keys})
        single = {k: (V[k]['correct'], V[k]['cost']) for k in keys}
        report[f'{variant}'] = dict(all=cells_of(single, O, keys), holdout=cells_of(single, O, [k for k in keys if holdout(k[1])]))
        allp = defaultdict(list)
        for k in keys: allp[(k[0], k[1])].append(V[k])
        vals = sorted(V[k]['mlp'] for k in keys)
        for tag, T in (('frozenT', T_FROZEN), ('q2pct4090', vals[int(0.02 * len(vals))])):
            ch = {}
            for k in keys:
                nxt = (k[0], k[1], seeds[(seeds.index(k[2]) + 1) % len(seeds)])
                r0 = V[k]
                if r0['mlp'] >= T or nxt not in V: ch[k] = (r0['correct'], r0['cost']); continue
                r1 = V[nxt]; best = max((r0, r1), key=lambda x: x['mlp'])
                ok = any(x['pred'] == best['pred'] and x['correct'] for x in allp[(k[0], k[1])])
                ch[k] = (ok, r0['cost'] + r1['cost'])
            report[f'{variant}+swap2[{tag}]'] = dict(T=T, all=cells_of(ch, O, keys), holdout=cells_of(ch, O, [k for k in keys if holdout(k[1])]))
    json.dump(report, open(a.json, 'w'), indent=1)
    for k, v in report.items():
        s = v['all']
        print(f"{k:32s} Δ{s['delta']:+5.2f} [{s['ci'][0]:+.2f},{s['ci'][1]:+.2f}] save{s['save']:5.1f}% pass {s['passed']}/{s['total']} worst{s['worst']:+5.2f} minsave{s['minsave']:5.1f}")
if __name__ == '__main__': main()
