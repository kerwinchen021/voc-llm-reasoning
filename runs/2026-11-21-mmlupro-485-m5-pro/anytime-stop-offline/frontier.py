import pickle, numpy as np, collections
R, B = pickle.load(open('ckpt.pkl', 'rb'))
PANELS = ['mmlupro847', 'mmlu179', 'tabmwp223', 'mmlupro477', 'mathbench257']

def at_cap(b, r, cap, rescue=False):
    rows = b['rows']
    for row in rows:
        if row['t'] >= cap and not row['final']:
            return row['correct_now'], row['gen_stop'], row['sub_stop']
    last = rows[-1]
    c = last['correct_now'] if rescue else int(r['correct'])
    return c, b['total_gen'], b['total_sub']

def summary(sel):
    out = {}
    for p in PANELS:
        for s in sorted({r['seed'] for r, b in zip(R, B) if r['panel'] == p}):
            ix = [i for i, r in enumerate(R) if r['panel'] == p and r['seed'] == s]
            out[(p, s)] = ix
    return out
G = summary(None)
if __name__ == '__main__':
    for cap in [256, 384, 512, 640, 768, 1024, 10**9]:
        line = []
        for (p, s), ix in G.items():
            base_c = sum(R[i]['correct'] for i in ix); base_g = sum(B[i]['total_gen'] for i in ix)
            res = [at_cap(B[i], R[i], cap) for i in ix]
            c = sum(x[0] for x in res); g = sum(x[1] for x in res)
            line.append(f"{p[:6]}{str(s)[-2:]} {100*(c-base_c)/len(ix):+5.1f}pp {100*(1-g/base_g):5.1f}%")
        print(cap, ' | '.join(line))
    # rescue only (format) and oracle best stop
    line=[]; line2=[]
    for (p, s), ix in G.items():
        base_c = sum(R[i]['correct'] for i in ix)
        resc = sum(B[i]['rows'][-1]['correct_now'] for i in ix)
        anyc = sum(max(max(r['correct_now'] for r in B[i]['rows']), R[i]['correct']) for i in ix)
        line.append(f"{p[:6]}{str(s)[-2:]} rescue {100*(resc-base_c)/len(ix):+.1f} oracle-any {100*(anyc-base_c)/len(ix):+.1f}")
    print('\n'.join(line))
