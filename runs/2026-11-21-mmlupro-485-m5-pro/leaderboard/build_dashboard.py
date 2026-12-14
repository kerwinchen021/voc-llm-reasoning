"""Build CSVs for the interactive VoC leaderboard dashboard (ours vs external methods).
Each method: per (cohort, question, seed) generated tokens + correctness, compared with Original70 on the same GPU.
Outputs dashboard/methods.csv, dashboard/cells.csv, dashboard/tokens.csv. Rerun after any new batch (voc-batch-4 rows appear automatically)."""
import csv, glob, json, math, random, re, sys, hashlib
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; RUN = HERE.parent; OUT = HERE / 'dashboard'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(RUN / 'ext-baselines-a' / 'analysis'))
import eval_external as ee
SEEDS = [103303, 103307, 103311, 103313]
def norm(a):
    if not a: return None
    m = re.search(r'\\boxed\s*\{(.*)\}', a, re.S); s = (m.group(1) if m else a).strip().replace(' ', '').replace('$', '').replace(',', '')
    try: return str(round(float(s), 6))
    except Exception: return s
def load_o70(dirs):
    O = {}
    for d in dirs:
        for f in glob.glob(str(RUN / d / 'results/out/batches/*/*.json')):
            b = json.load(open(f))
            for r in b['arms']['original70']['rows']:
                O[(b['panel'], r['problem_id'], r['seed'])] = dict(correct=bool(r['correct']), cost=r['full_generated_tokens'])
    return O
def load_v60(globs, arm=None):
    V = {}
    for g in globs:
        for f in glob.glob(str(RUN / g)):
            b = json.load(open(f))
            rows = b['arms'][arm]['rows'] if arm else b['arm']['rows']
            sig = b.get('signals', {})
            for r in rows:
                lp = ((sig.get(r['id']) or {}).get('answer') or {}).get('lp') or []
                V[(b['panel'], r['id'], r['seed'])] = dict(pred=norm(r['accepted']), correct=bool(r['correct']), cost=r['output_tokens'],
                                                          mlp=sum(lp) / len(lp) if lp else -99.0)
    return V
def swap2(V, T):
    allp = defaultdict(list)
    for k, v in V.items(): allp[(k[0], k[1])].append(v)
    out = {}
    for k, r0 in V.items():
        nxt = (k[0], k[1], SEEDS[(SEEDS.index(k[2]) + 1) % 4])
        if r0['mlp'] >= T or nxt not in V: out[k] = (r0['correct'], r0['cost']); continue
        r1 = V[nxt]; best = max((r0, r1), key=lambda x: x['mlp'])
        out[k] = (any(x['pred'] == best['pred'] and x['correct'] for x in allp[(k[0], k[1])]), r0['cost'] + r1['cost'])
    return out
O5090 = load_o70(['o70-5090', 'o70-seeds']); O4090 = load_o70(['o70-4090-a', 'o70-4090-b', 'o70-4090-c'])
methods = []  # (id, name, family, origin, hw, config, {key:(ok,cost)}, O)
def plain(V): return {k: (v['correct'], v['cost']) for k, v in V.items()}
c416 = load_v60(['voc-batch-2/results/out/batches/p64_c416/*/*.json', 'voc-batch-3/results/out/batches/p64_c416/*/*.json'])
c448 = load_v60(['voc-batch-1/results/out/batches/p64_c448/*/*.json', 'voc-batch-3/results/out/batches/p64_c448/*/*.json'])
c512 = load_v60(['voc-batch-3/results/out/batches/p64_c512/*/*.json']); c512.update(load_v60(['v60-signal/results/out/batches/*/*.json'], arm='v60_512'))
T = -0.2960497596153846
methods += [('ours_c416_swap2_5090', 'v60 + 低置信度补跑（上限 416）', 'VoC（我们）', 'ours', 'RTX 5090', '补跑最没把握的 2%', swap2(c416, T), O5090),
            ('ours_c512_5090', 'v60（上限 512）', 'VoC（我们）', 'ours', 'RTX 5090', '前缀 64，答案上限 512', plain(c512), O5090),
            ('ours_c448_5090', 'v60（上限 448）', 'VoC（我们）', 'ours', 'RTX 5090', '前缀 64，答案上限 448', plain(c448), O5090),
            ('ours_c416_5090', 'v60（上限 416）', 'VoC（我们）', 'ours', 'RTX 5090', '前缀 64，答案上限 416', plain(c416), O5090)]
# v68 (2026-12-01): per-token exit inside the v60 answer; out-of-fold (cross-fitted by question) expected correctness / tokens per row
V68 = RUN / 'v68-answer/analysis/V68_PERROW.json'
if V68.exists():
    for mid, name, cfg, d in json.load(open(V68)):
        res = {}
        for k, (ok, cost) in d.items():
            p_, q_, s_ = k.split('|'); res[(p_, q_, int(s_))] = (ok, cost)
        methods.append((mid, name, 'VoC（我们）', 'ours', 'RTX 5090', cfg, res, O5090))
for cap in ('416', '448', '512'):  # voc-batch-4 (RTX 4090), appears once its results are fetched
    man = RUN / 'voc-batch-4/results/out/manifest.json'
    done = man.exists() and json.load(open(man)).get('status') == 'complete'
    V = load_v60([f'voc-batch-4/results/out/batches/p64_c{cap}/*/*.json', f'voc-batch-5/results/out/batches/p64_c{cap}/*/*.json']) if done else {}
    if V:
        methods.append((f'ours_c{cap}_4090', f'v60（上限 {cap}）', 'VoC（我们）', 'ours', 'RTX 4090', f'前缀 64，答案上限 {cap}', plain(V), O4090))
        if cap == '416' and False: methods.append(('ours_c416_swap2_4090', 'v60 + 低置信度补跑（上限 416）', 'VoC（我们）', 'ours', 'RTX 4090', '补跑最没把握的 2%（5090 上冻结的阈值）', swap2(V, T), O4090))
rows, ref, keys = ee.load(str(RUN / 'ext-baselines-a/results/out'), [str(RUN / 'o70-4090-a/results/out'), str(RUN / 'o70-4090-b/results/out')])
final = json.load(open(RUN / 'ext-baselines-a/analysis/EXT_A_SCORES.json'))['final']
M = ee.methods(); G = ee.group_methods(rows, ref, keys)
NAMES = {'deer': ('DEER', '早停'), 'codestop': ('CoDE-Stop', '早停'), 'dynasor': ('Dynasor-CoT', '早停'), 'es_conv': ('答案收敛早停', '早停'),
         'halt_entropy': ('HALT 熵停止', '早停'), 's1_budget': ('s1 预算强制', '预算'), 'nothinking': ('NoThinking', '不思考'),
         'nothinking_vote4': ('NoThinking ×4 投票', '不思考'), 'native_sc4': ('自洽投票（原生思考 ×4）', '投票'), 'esc_w2': ('ESC 早停自洽', '投票'),
         'original70_sc4': ('Original70 ×4 投票', '投票'), 'native_full': ('原生思考 1024 + 完整作答', '对照'), 'native_short': ('原生思考 1024 + 短答', '对照')}
ROLE = {'paper_default': '论文默认', 'tuned': '调到省一半', 'tuned_no_saving': '调参（省不到一半）', 'only': ''}
for key, f in final.items():
    fam, cfg, role = f['family'], f['config'], f['role']
    res0 = G[fam] if fam in G else {k: M[fam][cfg](rows[k]) for k in keys}
    res = {(rows[k]['panel'], k[0], k[1]): v for k, v in res0.items()}
    nm, cat = NAMES.get(fam, (fam, '其他'))
    origin = 'control' if cat == '对照' else 'external'
    label = nm + (f'（{ROLE[role]}）' if ROLE.get(role) else '')
    methods.append((f'ext_{fam}_{role}', label, cat, origin, 'RTX 4090', cfg if cfg != '-' else '—', res, O4090))
for hw, O in (('RTX 5090', O5090), ('RTX 4090', O4090)):
    methods.append((f"base_o70_{hw[-4:]}", 'Original70（基准）', '基准', 'baseline', hw, '原始策略', {k: (v['correct'], v['cost']) for k, v in O.items()}, O))

def per_q_seconds(pats, arm=None):
    """Measured wall seconds per question-seed (batches of 8 run together), from the run's own batch receipts."""
    sec = n = 0
    for pat in pats:
        for f in glob.glob(str(RUN / pat)):
            b = json.load(open(f)); a = b['arms'][arm] if arm else b['arm']; sec += a['seconds']; n += len(b['ids'])
    return (sec / n) if n else None
def ext_rate():
    tot = tok = 0
    for f in glob.glob(str(RUN / 'ext-baselines-a/results/out/batches/*/*.json')):
        a = json.load(open(f))['arm']; s = a['seconds']; tot += s['native'] + s['full'] + s['nothink']
        tok += sum(r['think_tokens'] + r['full']['n'] + r['nothink']['n'] for r in a['rows'])
    return tot / tok
EXT_RATE = ext_rate()
SECS = {'ours_c512_5090': per_q_seconds(['voc-batch-3/results/out/batches/p64_c512/*/*.json']),
        'ours_c448_5090': per_q_seconds(['voc-batch-1/results/out/batches/p64_c448/*/*.json', 'voc-batch-3/results/out/batches/p64_c448/*/*.json']),
        'ours_c416_5090': per_q_seconds(['voc-batch-2/results/out/batches/p64_c416/*/*.json', 'voc-batch-3/results/out/batches/p64_c416/*/*.json']),
        'base_o70_4090': per_q_seconds(['o70-4090-a/results/out/batches/*/*.json', 'o70-4090-b/results/out/batches/*/*.json', 'o70-4090-c/results/out/batches/*/*.json'], 'original70'),
        'base_o70_5090': per_q_seconds(['o70-5090/results/out/batches/*/*.json', 'o70-seeds/results/out/batches/*/*.json'], 'original70')}
for cap in ('416', '448', '512'):
    SECS[f'ours_c{cap}_4090'] = per_q_seconds([f'voc-batch-4/results/out/batches/p64_c{cap}/*/*.json', f'voc-batch-5/results/out/batches/p64_c{cap}/*/*.json'])
def boot(byq, B=1000):
    qs = list(byq); rng = random.Random(0); out = []
    for _ in range(B):
        s = n = 0
        for q in (rng.choice(qs) for _ in qs): s += byq[q][0]; n += byq[q][1]
        out.append(100 * s / n)
    out.sort(); return out[int(.025 * B)], out[int(.975 * B) - 1]
def seconds_of(mid, mean_cost):
    if SECS.get(mid):
        return dict(seconds_per_q=round(SECS[mid], 2), seconds_source='实测')
    if mid.startswith('ours_v68') and SECS.get('ours_c512_5090'):
        base = sum(v['cost'] for v in c512.values()) / len(c512)
        return dict(seconds_per_q=round(SECS['ours_c512_5090'] * mean_cost / base, 2), seconds_source='估算（按实测 v60 上限 512 的速度按生成 token 折算；每 token 决策的小网络计算未计入）')
    if mid == 'ours_c416_swap2_5090' and SECS.get('ours_c416_5090'):
        base = sum(v['cost'] for v in c416.values()) / len(c416)
        return dict(seconds_per_q=round(SECS['ours_c416_5090'] * mean_cost / base, 2), seconds_source='估算（按实测 v60 上限 416 的速度折算）')
    if mid.startswith('ext_original70_sc4') and SECS.get('base_o70_4090'):
        return dict(seconds_per_q=round(4 * SECS['base_o70_4090'], 2), seconds_source='估算（4 × 实测 Original70）')
    return dict(seconds_per_q=round(EXT_RATE * mean_cost, 2), seconds_source='估算（离线回放，按同卡原生生成速度折算）')
mrows, crows, trows = [], [], []
EDGES = list(range(0, 2049, 128)) + [10 ** 9]
for mid, name, fam, origin, hw, cfg, res, O in methods:
    ks = [k for k in res if k in O]
    if not ks: continue
    ok = sum(res[k][0] for k in ks); ok0 = sum(O[k]['correct'] for k in ks); n = len(ks)
    cost = [res[k][1] for k in ks]; cost0 = sum(O[k]['cost'] for k in ks)
    byq = defaultdict(lambda: [0, 0])
    for k in ks: byq[(k[0], k[1])][0] += res[k][0] - O[k]['correct']; byq[(k[0], k[1])][1] += 1
    lo, hi = boot(byq)
    cells = defaultdict(lambda: [0, 0, 0, 0, 0])
    for k in ks:
        c = cells[(k[0], k[2])]; c[0] += 1; c[1] += res[k][0]; c[2] += O[k]['correct']; c[3] += res[k][1]; c[4] += O[k]['cost']
    cl = []
    for (p, s), c in sorted(cells.items()):
        d = 100 * (c[1] - c[2]) / c[0]; sv = 100 * (1 - c[3] / c[4]); ps = d >= 0.10 and sv >= 50
        cl.append((d, sv, ps)); crows.append(dict(method=mid, cohort='MMLU-Pro' if p.startswith('mmlu') else 'TabMWP', seed=s, delta_pp=round(d, 2), saving_pct=round(sv, 1), passes=int(ps)))
    panel = {}
    for p in ('mmlupro477', 'tabmwp623'):
        pk = [k for k in ks if k[0] == p]
        panel[p] = 100 * (sum(res[k][0] for k in pk) - sum(O[k]['correct'] for k in pk)) / len(pk) if pk else float('nan')
    sc = sorted(cost); q = lambda x: sc[min(len(sc) - 1, int(x * len(sc)))]
    mrows.append(dict(method=mid, name=name, family=fam, origin=origin, gpu=hw, config=cfg, pairs=n, accuracy=round(100 * ok / n, 2),
                      original70_accuracy=round(100 * ok0 / n, 2), delta_pp=round(100 * (ok - ok0) / n, 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                      mean_tokens=round(sum(cost) / n, 1), original70_mean_tokens=round(cost0 / n, 1), saving_pct=round(100 * (1 - sum(cost) / cost0), 1),
                      cells_passed=sum(c[2] for c in cl), cells_total=len(cl), worst_cell_pp=round(min(c[0] for c in cl), 2),
                      min_cell_saving_pct=round(min(c[1] for c in cl), 1), mmlupro_delta_pp=round(panel['mmlupro477'], 2), tabmwp_delta_pp=round(panel['tabmwp623'], 2),
                      **seconds_of(mid, sum(cost) / n),
                      tokens_p10=q(.1), tokens_p25=q(.25), tokens_median=q(.5), tokens_p75=q(.75), tokens_p90=q(.9)))
    for a, b in zip(EDGES, EDGES[1:]):
        trows.append(dict(method=mid, bin_low=a, bin_high=(b if b < 10 ** 9 else ''), share_pct=round(100 * sum(a <= x < b for x in cost) / n, 2)))
def w(name, rs):
    with open(OUT / name, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rs[0])); wr.writeheader(); wr.writerows(rs)
w('methods.csv', mrows); w('cells.csv', crows); w('tokens.csv', trows)
for r in mrows: print(f"{r['name']:34s} {r['gpu']} Δ{r['delta_pp']:+6.2f} save{r['saving_pct']:7.1f} pass {r['cells_passed']}/{r['cells_total']}")
