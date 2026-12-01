"""Leaderboard 2026-11-30: stochastic-reasoning tracks (free-form answers, same questions, same token accounting).
Writes index.html (interactive SVG charts + tables, dated rows) and preview.png."""
import json, sys, html
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import matplotlib.ticker

W = '/root/w'; OUT = sys.argv[1]


def nested_mean(path):
    n = json.load(open(path)); out = []
    for b, f in sorted(n.items(), key=lambda t: int(t[0])):
        m = lambda i, j: sum(x[i][j] for x in f) / len(f)
        out.append(dict(budget=int(b), acc=m('learned', 0), tok=m('learned', 1), facc=m('fixed', 0), ftok=m('fixed', 1)))
    return out


def fixed_frontier(path):
    return [(p[0], p[1], p[3]) for p in json.load(open(path))['frontier']['fixed_all']]


def name_fixed(lbl):
    if 'agree-2' in lbl: return f'固定升级：两票一致就停（{lbl.split()[0]}，最多 {lbl.split("M=")[1].split()[0]} 个）'
    if 'K=1' in lbl: return f'单样本（思考 {lbl.split()[0][1:]}，T={lbl.split()[1][1:]}）'
    return f'多数投票 ×{lbl.split("K=")[1]}（思考 {lbl.split()[0][1:]}，T={lbl.split()[1][1:]}）'


tracks = []
for mo, name in (('17b', 'Qwen3-1.7B'), ('06b', 'Qwen3-0.6B')):
    rows = []
    for tok, acc, lbl in fixed_frontier(f'{W}/v63/GATED_{mo}.json'):
        rows.append(dict(method=name_fixed(lbl), ours=False, date='2026-11-29', acc=acc, tok=tok, note='固定策略，事后挑最好的配置（偏乐观）'))
    for p in nested_mean(f'{W}/v63/GATED_NESTED_{mo}.json'):
        rows.append(dict(method=f'VoC-S（我们）预算 ≤{p["budget"]:,}', ours=True, date='2026-11-30', acc=p['acc'], tok=p['tok'],
                         note='学到的隐状态价值决定每题作答/接着想/重采；参数在另一半题上选'))
    tracks.append(dict(id=f't{mo}', title=f'{name} · 1,100 道开发题 · 每题最多 8 个样本（v63/v64）', rows=rows))

LAB = {'vocs': ('VoC-S 同轨迹续写（我们）', True), 'voca': ('随时检查 VoC（每 32 token 短答案，我们）', True),
       'fixed': ('最好固定策略（单样本 / 多数投票）', False), 'dynasor': ('答案稳定就停（Dynasor 式复现）', False), 'deer': ('答案置信度早停（DEER 式复现）', False),
       'probe': ('隐状态阈值早停（Zhang et al. / LYNX 式复现）', False), 'deepconf': ('置信度加权投票 + 早停（DeepConf 式复现）', False)}
for mo, name in (('17b', 'Qwen3-1.7B'), ('06b', 'Qwen3-0.6B')):
    v65 = json.load(open(f'{W}/v65/V65_{mo}.json'))['nested']
    rows = []
    for k, (lab, ours) in LAB.items():
        seen = set()
        for bb, v in sorted(v65.get(k, {}).items(), key=lambda t: int(t[0])):
            key = (round(v['acc'], 1), round(v['tok']))
            if key in seen: continue
            seen.add(key); rows.append(dict(method=f'{lab} 预算 ≤{int(bb):,}', ours=ours, date='2026-12-01', acc=v['acc'], tok=v['tok'], note='同一批轨迹；参数在另一半题上选'))
    tracks.append(dict(id=f't{mo}v65', title=f'{name} · 1,100 道开发题 · 每题 6 条思考轨迹，同一轨迹可续写（v65）', rows=rows))

for mo, name, nq in (('17b', 'Qwen3-1.7B', 200), ('06b', 'Qwen3-0.6B', 300)):
    v67 = json.load(open(f'{W}/v67/V67_{mo}.json'))
    N = v67['nested']; rows = []
    LAB7 = {'paid-stop-final': ('停止思考 + 写完整答案，读写完后的隐状态决定何时停（判断用的试写不计 token）', True),
            'vocs-2trace': ('VoC-S（2 条轨迹，同轨迹续写，我们）', True), 'free-Q-greedy': ('每步免费信号决定何时停止思考 + 写完整答案（我们）', True),
            'fixed': ('固定思考长度后写完整答案（预算强制）', False)}
    for k, (lab, ours) in LAB7.items():
        seen = set()
        for bb, v in sorted(N.get(k, {}).items(), key=lambda t: int(t[0])):
            key = (round(v['acc'], 1), round(v['tok']))
            if key in seen: continue
            seen.add(key); rows.append(dict(method=f'{lab} 预算 ≤{int(bb):,}', ours=ours, date='2026-12-01', acc=v['acc'], tok=v['tok'], note='同一批轨迹；参数在另一半题上选'))
    # strict accounting of the paid rule (every generated write-up counts)
    pr = [r for r in v67['rows'] if r[0] == 'paid-stop-strict']
    for bb in (1500, 2000, 3000):
        got = []
        for f in (0, 1):
            c = [r for r in pr if r[2] == f and r[6] <= bb]
            if not c: got = None; break
            x = max(c, key=lambda r: r[5]); got.append((x[3], x[4]))
        if got: rows.append(dict(method=f'同上，所有试写都计 token（严格记账）预算 ≤{bb:,}', ours=True, date='2026-12-01', acc=100 * np.mean([g[0] for g in got]), tok=float(np.mean([g[1] for g in got])), note='严格记账：每次试写的答案都算生成 token'))
    tracks.append(dict(id=f't{mo}v67', title=f'{name} · {nq} 道开发题 × 2 条轨迹 · 每 32 token 可停止思考并写完整答案（v67）', rows=rows))

LAB6 = {'fixed': ('固定停止位置', False), 'dynasor': ('答案稳定就停（Dynasor 式）', False), 'deer': ('答案置信度早停（DEER 式）', False),
        'probe': ('隐状态阈值早停（Zhang et al. / LYNX 式）', False), 'Q-softmax-D1': ('每 token 小 Q 网络 · 按概率抽（我们）', True),
        'Q-gate-D1': ('每 token 小 Q 网络 · 学到何时取最高/何时抽（我们）', True), 'Q-greedy-D1': ('每 token 小 Q 网络 · 取最高（我们）', True)}
for path, title, date in ((f'{W}/v66/V66b_06b.json', 'Qwen3-0.6B · 200 道开发题 × 2 条轨迹 · 每个 token 都可决策（v66）', '2026-11-30'),
                          (f'{W}/v66c/V66b_06b_more.json', 'Qwen3-0.6B · 另外 300 道开发题 × 2 条轨迹 · 每个 token 都可决策（v66c，复现）', '2026-12-01'),
                          (f'{W}/v66c/V66b_17b.json', 'Qwen3-1.7B · 200 道开发题 × 2 条轨迹 · 每个 token 都可决策（v66c）', '2026-12-01')):
    try:
        v66 = json.load(open(path))['nested']
    except FileNotFoundError:
        continue
    rows = []
    for k, (lab, ours) in LAB6.items():
        seen = set()
        for bb, v in sorted(v66.get(k, {}).items(), key=lambda t: int(t[0])):
            key = (round(v['acc'], 1), round(v['tok']))
            if key in seen or v['tok'] < 100: continue
            seen.add(key); rows.append(dict(method=f'{lab} 预算 ≤{int(bb)}', ours=ours, date=date, acc=v['acc'], tok=v['tok'], note='同一批轨迹；参数在另一半题上选'))
    tracks.append(dict(id='tok' + path.split('/')[-1][6:-5], title=title, rows=rows))


def headline(rows):
    base = [r for r in rows if not r['ours']]; ours = [r for r in rows if r['ours']]
    if not base or not ours: return None
    b = max(base, key=lambda r: (r['acc'], -r['tok']))
    ok = [r for r in ours if r['acc'] >= b['acc'] - 1e-9]
    if not ok:
        best = None
        for o in ours:
            cand = [r for r in base if r['tok'] <= o['tok'] * 1.05]
            if not cand: continue
            c = max(cand, key=lambda r: r['acc'])
            if best is None or o['acc'] - c['acc'] > best[0]: best = (o['acc'] - c['acc'], o, c)
        return dict(best=b, ours=None, matched=dict(gain=best[0], ours=best[1], other=best[2]) if best else None)
    o = min(ok, key=lambda r: r['tok'])
    return dict(best=b, ours=o, saving=100 * (1 - o['tok'] / b['tok']), gain=o['acc'] - b['acc'])


for t in tracks: t['headline'] = headline(t['rows'])

# ---------- preview png ----------
nc_ = 3; nr_ = (len(tracks) + nc_ - 1) // nc_
fig, axs = plt.subplots(nr_, nc_, figsize=(5.4 * nc_, 4.3 * nr_))
for a_ in np.atleast_1d(axs).ravel()[len(tracks):]: a_.axis('off')
for a, t in zip(np.atleast_1d(axs).ravel(), tracks):
    b = [r for r in t['rows'] if not r['ours']]; o = sorted([r for r in t['rows'] if r['ours']], key=lambda r: r['tok'])
    a.scatter([r['tok'] for r in b], [r['acc'] for r in b], s=28, color='#9aa5ab', label='others / fixed', zorder=2)
    groups = {}
    for r in o: groups.setdefault(r['method'].split('预算')[0].strip(), []).append(r)
    cols = ['#d0632a', '#1f6f8b', '#2e7d4f', '#8a5aa8', '#b5651d']
    order = sorted(groups.items(), key=lambda kv: (0 if kv[0].startswith('VoC-S') or '按概率' in kv[0] else 1))
    for (g, rr), c in zip(order, cols):
        rr = sorted(rr, key=lambda r: r['tok']); a.plot([r['tok'] for r in rr], [r['acc'] for r in rr], '-o', color=c, ms=4.5, lw=2, label=g.replace('（我们）', ' (ours)'), zorder=3)
    h = t['headline']
    if h and not h.get('ours') and h.get('matched'):
        mm = h['matched']
        a.annotate(f"{mm['gain']:+.1f} pp vs best rule at same tokens\n({mm['other']['acc']:.1f}% @ {mm['other']['tok']:,.0f})", xy=(mm['ours']['tok'], mm['ours']['acc']),
                   xytext=(0.03, 0.97), textcoords='axes fraction', va='top', fontsize=8.5, color='#d0632a', fontweight='bold', arrowprops=dict(arrowstyle='->', color='#d0632a', lw=1.2))
        a.plot([mm['other']['tok']], [mm['other']['acc']], 'o', mfc='none', mec='#5d6c73', ms=11, mew=1.5)
    if h and h.get('ours'):
        a.annotate(f"{h['gain']:+.1f} pp, {h['saving']:.0f}% fewer tokens\nvs best other ({h['best']['acc']:.1f}% @ {h['best']['tok']:,.0f})", xy=(h['ours']['tok'], h['ours']['acc']),
                   xytext=(0.03, 0.97), textcoords='axes fraction', va='top', fontsize=8.5, color='#d0632a', fontweight='bold',
                   arrowprops=dict(arrowstyle='->', color='#d0632a', lw=1.2))
        a.plot([h['best']['tok']], [h['best']['acc']], 'o', mfc='none', mec='#5d6c73', ms=11, mew=1.5)
    a.set_xscale('log'); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{v/1000:g}k' if v >= 1000 else f'{v:g}')); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xticks([v for v in (100, 150, 200, 300, 400, 500, 1000, 2000, 3000, 5000) if min(r['tok'] for r in t['rows']) * .8 <= v <= max(r['tok'] for r in t['rows']) * 1.2]); a.set_xlabel('generated tokens per question (log)'); a.set_ylabel('accuracy (%)')
    parts = t['title'].split(' · '); a.set_title(parts[0] + '\n' + ' · '.join(parts[1:]), fontsize=9.5, loc='left'); a.grid(alpha=.25)
    a.legend(fontsize=6.5, frameon=False, loc='lower right')
fig.tight_layout(); fig.savefig(f'{OUT}/preview.png', dpi=130)

# ---------- html ----------
data = json.dumps(tracks, ensure_ascii=False)
H = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VoC 排行榜 · 随机推理赛道（2026-12-01）</title>
<style>
:root{{--ink:#1d2b33;--mut:#5d6c73;--line:#d9dfdc;--bg:#f8f7f3;--ours:#d0632a;--oth:#9aa5ab}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"PingFang SC",sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:26px 20px 60px}}h1{{font-size:1.85rem;margin:.2rem 0 .4rem}}h2{{font-size:1.2rem;margin:0 0 .3rem}}
.mut{{color:var(--mut);font-size:.9rem}}.card{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:16px 0}}
.head{{font-size:1.35rem;font-weight:700;color:var(--ours)}}svg text{{font-size:11px;fill:#5d6c73}}
table{{border-collapse:collapse;width:100%;font-size:.86rem;font-variant-numeric:tabular-nums}}th,td{{border-bottom:1px solid #e6eae8;padding:5px 8px;text-align:right;white-space:nowrap}}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3),td:last-child,th:last-child{{text-align:left}}td:last-child{{white-space:normal;color:var(--mut);min-width:260px}}
tr.ours td{{background:#fdf1ea}}tr.ours td:nth-child(2){{color:var(--ours);font-weight:600}}
.tip{{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:6px;padding:6px 8px;font-size:.8rem;box-shadow:0 4px 14px rgba(0,0,0,.12);display:none;max-width:300px}}
.chartwrap{{display:grid;grid-template-columns:1fr;gap:10px}}.chartwrap svg{{max-width:820px}}
.tw{{max-height:420px;overflow:auto}}
</style><main>
<p class="mut">LLM Generative AI / VoC · 排行榜（随机推理赛道）· 2026-12-01 更新 · 所有行同一批题、同一 token 记账（思考 + 答案的生成 token），开发数据</p>
<h1>排行榜：用更少的 token 拿更高的准确率</h1>
<p>每个赛道里，<b style="color:var(--ours)">橙色</b>是我们的模型（标明日期），灰色是固定策略和按论文规则复现的外部方法。
“我们的”行的参数都是在一半题上选、在另一半题上评；固定策略取事后最好的配置（对它们偏乐观）。
v60 四选一赛道（与 Original70 和 15 种外部方法对比）见旧排行榜。</p>
<div id="tracks"></div><div class="tip" id="tip"></div>
<script>
const TR={data};
const tip=document.getElementById('tip');
function fmt(x,d=1){{return Number(x).toFixed(d)}}
function chart(t){{
  const W=640,H=380,m={{l:52,r:16,t:14,b:44}};
  const xs=t.rows.map(r=>r.tok),ys=t.rows.map(r=>r.acc);
  const x0=Math.log10(Math.min(...xs)*0.85),x1=Math.log10(Math.max(...xs)*1.15);
  const y0=Math.floor(Math.min(...ys)-2),y1=Math.ceil(Math.max(...ys)+2);
  const X=v=>m.l+(Math.log10(v)-x0)/(x1-x0)*(W-m.l-m.r),Y=v=>H-m.b-(v-y0)/(y1-y0)*(H-m.t-m.b);
  let s=`<svg viewBox="0 0 ${{W}} ${{H}}" width="100%">`;
  for(let v=Math.ceil(y0);v<=y1;v+=Math.max(1,Math.round((y1-y0)/6))){{s+=`<line x1="${{m.l}}" x2="${{W-m.r}}" y1="${{Y(v)}}" y2="${{Y(v)}}" stroke="#eef1ef"/><text x="${{m.l-6}}" y="${{Y(v)+4}}" text-anchor="end">${{v}}%</text>`}}
  [100,200,300,500,700,1000,1500,2000,3000,5000,7000].forEach(v=>{{if(Math.log10(v)>=x0&&Math.log10(v)<=x1)s+=`<line x1="${{X(v)}}" x2="${{X(v)}}" y1="${{m.t}}" y2="${{H-m.b}}" stroke="#f2f4f3"/><text x="${{X(v)}}" y="${{H-m.b+16}}" text-anchor="middle">${{v>=1000?v/1000+'k':v}}</text>`}});
  s+=`<text x="${{(W+m.l)/2}}" y="${{H-6}}" text-anchor="middle">每题生成 token（对数）</text>`;
  const groups={{}};t.rows.filter(r=>r.ours).forEach(r=>{{const g=r.method.split('预算')[0].trim();(groups[g]=groups[g]||[]).push(r)}});
  const cols=['#d0632a','#1f6f8b','#2e7d4f','#8a5aa8','#b5651d'];let gi=0;
  for(const g of Object.keys(groups).sort((a,b)=>((b.startsWith('VoC-S')||b.includes('按概率'))?1:0)-((a.startsWith('VoC-S')||a.includes('按概率'))?1:0))){{const rr=groups[g].sort((a,b)=>a.tok-b.tok);s+=`<polyline fill="none" stroke="${{cols[gi%4]}}" stroke-width="2.2" points="${{rr.map(r=>X(r.tok)+','+Y(r.acc)).join(' ')}}"/>`;
    rr.forEach(r=>{{s+=`<circle cx="${{X(r.tok)}}" cy="${{Y(r.acc)}}" r="5" fill="${{cols[gi%4]}}" data-i="${{t.rows.indexOf(r)}}"/>`}});gi++}}
  t.rows.filter(r=>!r.ours).forEach(r=>{{s+=`<circle cx="${{X(r.tok)}}" cy="${{Y(r.acc)}}" r="4.5" fill="#9aa5ab" data-i="${{t.rows.indexOf(r)}}"/>`}});
  return s+'</svg>';
}}
function table(t){{
  const rr=[...t.rows].sort((a,b)=>b.acc-a.acc||a.tok-b.tok);
  return `<div class="tw"><table><tr><th>#</th><th>方法</th><th>日期</th><th>准确率</th><th>token/题</th><th>说明</th></tr>`+
   rr.map((r,i)=>`<tr class="${{r.ours?'ours':''}}"><td>${{i+1}}</td><td>${{r.method}}</td><td>${{r.date}}</td><td>${{fmt(r.acc)}}%</td><td>${{Math.round(r.tok).toLocaleString()}}</td><td>${{r.note}}</td></tr>`).join('')+'</table></div>';
}}
const box=document.getElementById('tracks');
TR.forEach(t=>{{
  const h=t.headline;let hl='';
  if(h&&h.ours)hl=`<div class="head">${{h.ours.method}}：${{fmt(h.ours.acc)}}% @ ${{Math.round(h.ours.tok).toLocaleString()}} token —— 比对照里最好的“${{h.best.method}}”（${{fmt(h.best.acc)}}% @ ${{Math.round(h.best.tok).toLocaleString()}}）准确率 ${{h.gain>=0?'+':''}}${{fmt(h.gain)}} pp、少用 ${{fmt(h.saving,0)}}% token</div>`;
  else if(h){{hl=`<div class="head" style="color:#b5651d">准确率上限还没超过最好的对照（${{h.best.method}} ${{fmt(h.best.acc)}}% @ ${{Math.round(h.best.tok)}}）</div>`;
    if(h.matched)hl+=`<div class="head">同等 token 下：${{h.matched.ours.method}} ${{fmt(h.matched.ours.acc)}}% @ ${{Math.round(h.matched.ours.tok)}}，比同 token 内最好的“${{h.matched.other.method}}”（${{fmt(h.matched.other.acc)}}% @ ${{Math.round(h.matched.other.tok)}}）高 ${{fmt(h.matched.gain)}} pp</div>`}}
  const d=document.createElement('section');d.className='card';
  d.innerHTML=`<h2>${{t.title}}</h2>${{hl}}<div class="chartwrap"><div>${{chart(t)}}</div>${{table(t)}}</div>`;box.appendChild(d);
  d.querySelectorAll('circle').forEach(c=>{{c.addEventListener('mousemove',e=>{{const r=t.rows[+c.dataset.i];tip.style.display='block';tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';
    tip.innerHTML=`<b>${{r.method}}</b><br>${{fmt(r.acc)}}% · ${{Math.round(r.tok).toLocaleString()}} token/题<br>${{r.date}} · ${{r.note}}`}});c.addEventListener('mouseleave',()=>tip.style.display='none')}});
}});
</script></main></html>"""
open(f'{OUT}/index.html', 'w').write(H)
print(json.dumps([dict(id=t['id'], n=len(t['rows']), head=(t['headline'] and t['headline'].get('ours') and
                    dict(ours=t['headline']['ours']['method'], acc=round(t['headline']['ours']['acc'], 1), tok=round(t['headline']['ours']['tok']),
                         best=t['headline']['best']['method'], bacc=round(t['headline']['best']['acc'], 1), btok=round(t['headline']['best']['tok']),
                         saving=round(t['headline']['saving'], 1), gain=round(t['headline']['gain'], 2))) or (t['headline'] and t['headline'].get('matched') and
                    dict(matched_ours=t['headline']['matched']['ours']['method'], acc=round(t['headline']['matched']['ours']['acc'], 1), tok=round(t['headline']['matched']['ours']['tok']),
                         other=t['headline']['matched']['other']['method'], oacc=round(t['headline']['matched']['other']['acc'], 1), otok=round(t['headline']['matched']['other']['tok'])))) for t in tracks], ensure_ascii=False, indent=1))
