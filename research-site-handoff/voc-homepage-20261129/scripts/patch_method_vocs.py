# Make VoC-S the main model on the method page (2026-11-30 evening)
import json, re, sys
A='runs/2026-11-21-mmlupro-485-m5-pro/v64-hidden/analysis'
H='research-site-handoff/voc/assets/replays/method-20261130/index.html'
s=open(H).read()
def nested(mo):
    n=json.load(open(f'{A}/GATED_NESTED_{mo}.json')); out={}
    for b,f in n.items():
        m=lambda i,j:sum(x[i][j] for x in f)/len(f)
        out[int(b)]=dict(la=m('learned',0),lt=m('learned',1),fa=m('fixed',0),ft=m('fixed',1),esc=m('learned',2))
    return out
N17,N06=nested('17b'),nested('06b')
def fmt(a,t): return f"{a:.1f}% @{t:,.0f}"
def dd(x): return ('+' if x>=0 else '−')+f"{abs(x):.1f}"
rows=''
for b in sorted(N17):
    a,c=N17[b],N06[b]; d1=a['la']-a['fa']
    lab='≤ '+f"{b:,}"
    bold=(b==1000)
    rows+=(f"<tr><td>{lab}</td><td>{'<b>' if bold else ''}{fmt(a['la'],a['lt'])}{'</b>' if bold else ''}</td><td>{fmt(a['fa'],a['ft'])}</td>"
           f"<td>{'<b>' if bold else ''}{dd(d1)}{'</b>' if bold else ''}</td><td>{fmt(c['la'],c['lt'])}</td><td>{fmt(c['fa'],c['ft'])}</td><td>{dd(c['la']-c['fa'])}</td>"
           f"<td>{a['esc']:.0f}% / {c['esc']:.0f}%</td></tr>\n")
esc_lo=min(min(v['esc'] for v in N17.values()),min(v['esc'] for v in N06.values()))
esc_hi=max(max(v['esc'] for v in N17.values()),max(v['esc'] for v in N06.values()))
ER=f"{esc_lo:.0f}–{esc_hi:.0f}%"
print('esc range',esc_lo,esc_hi)

TLDR=f'''<h2 id="tldr">0. 一页结论</h2>
<div class="card claim"><span class="tag">新主模型 · 开发集（嵌套选参）</span><b>VoC-S：学到的价值探针在每道题上决定“作答 / 接着想 / 重采 / 复核”</b><div class="big">1.7B：51.7% 对 43.9%，同为 ≈1k token/题（+7.8 pp）</div>
同预算下 1.7B 在 6 个预算上全部胜过最好的固定策略（+1.2～+7.8 pp），0.6B 6 个里 5 个胜（−0.7～+4.4 pp）。参数在一半题上选、另一半题上评。学到的探针在 <b>100%</b> 的题上被调用，在 {ER} 的题上决定继续加算力，其余题决定立刻作答。</div>
'''
assert s.count('<h2 id="tldr">0. 一页结论</h2>\n')==1
s=s.replace('<h2 id="tldr">0. 一页结论</h2>\n',TLDR)

i=s.index('<h2 id="system">'); j=s.index('<h2 id="train">')
old=s[i:j]
# keep the v60 flow block from the old section
k0=old.index('<div class="flow">'); k1=old.index('<h3>B. 随机推理层')
v60flow=old[k0:k1]
SYS=f'''<h2 id="system">2. 我们的系统长什么样</h2>
<div class="card">
<p>推理模型（Qwen3-0.6B / 1.7B）<b>全程冻结、一个参数都不改</b>。我们训练的是模型外面的<b>“计算价值”估计器</b>，由它决定每道题下一步把 token 花在哪里。论文第一句话列出的四种动作——<b>作答、接着想、复核、重来</b>——在主模型里全部由学到的价值来选。</p>
<h3>主模型：VoC-S（随机 VoC 控制器）</h3>
<div class="flow">
<div class="s"><b>① 便宜的第一答</b>思考上限 128（或 256），T=0.3，写出答案</div><div class="ar">→</div>
<div class="s l"><b>② 读价值</b>取答案末尾的隐状态，探针给出 p₁＝“这个答案对的概率”</div><div class="ar">→</div>
<div class="s l"><b>③ 作答还是加算力</b>p₁ ≥ θ → <span style="font-weight:700;color:var(--b)">STOP</span>，直接作答；否则继续</div><div class="ar">→</div>
<div class="s"><b>④ 接着想（CONTINUE）</b>思考上限升到 256/512 再答一次（T=0.3）</div><div class="ar">→</div>
<div class="s"><b>⑤ 重来（RESAMPLE）</b>再采新样本，T=0.6——温度来自定律②：样本多时要散</div><div class="ar">→</div>
<div class="s l"><b>⑥ 复核（CHECK）</b>每个答案按探针概率累计 Σp；领先第二名 ≥ τ 或已有 M 个答案就停</div></div>
<p class="mut">θ（第一答多有把握就停）、τ（加权票差多少才停）、M（最多几个答案）和思考上限阶梯，按 token 预算在一半题上选、在另一半题上评，两个方向各做一次（嵌套）。隐状态是模型生成答案时本来就算出来的，探针只是几十维的逻辑回归，部署时不多生成 token。</p>
<figure><img src="fig_vocs.png" alt="VoC-S 与最好固定策略的同预算对比"><figcaption>同预算下 VoC-S（橙）对最好的固定策略（灰方块：同样在一半题上选、另一半题上评）。虚线是“事后挑最好的固定策略”（偏乐观）；1.7B 在所有预算上都高于这条虚线。数字是同预算差值（百分点）。</figcaption></figure>
<table><tr><th>每题 token 上限</th><th>1.7B VoC-S</th><th>1.7B 最好固定</th><th>差</th><th>0.6B VoC-S</th><th>0.6B 最好固定</th><th>差</th><th>继续加算力的题（1.7B / 0.6B）</th></tr>
{rows}</table>
<p class="mut">“固定策略”包括：任意（思考上限, 温度）的单样本、任意样本数的多数投票、以及“两票一致就停”的固定升级流程。开发数据（1,100 题，MMLU-Pro 数学 + TabMWP，自由作答 \\boxed{{}} 判分）。</p>

<h3>它和 compute-optimal stochastic reasoning 是什么关系</h3>
<table><tr><th>论文的问题</th><th>我们找到的规律</th><th>在 VoC-S 里变成了哪个部件</th></tr>
<tr><td>① 再多一个样本值多少？</td><td>全错率 ≈ c·k<sup>−α</sup>，边际收益递减</td><td>不再对每题固定采 8 个：探针看“这道题还差多少把握”，只在值得的题上加样本（θ、τ、M）</td></tr>
<tr><td>② 什么时候随机、随机多少？</td><td>T* 随样本数上升：k=1 时多为 0.3，k ≥ 4 时 0.6</td><td>第一答和“接着想”用 T=0.3（求稳），之后的重采用 T=0.6（求散）</td></tr>
<tr><td>③ 算力怎么花最划算？</td><td>前沿 ≈ a + b·ln B；学会挑答案让斜率从每翻倍 +3.4–3.7 变成 +5.1–5.2 pp</td><td>同一个探针既决定“花不花”，又决定“信哪个答案”；VoC-S 就是在这条前沿上可直接部署的策略</td></tr></table>

<h3>和固定策略到底有什么区别</h3>
<ul><li><b>固定策略</b>对每道题做同样的事（例如“思考 256、采 1 个”、“采 8 个投票”、“两票一致就停”），不看这道题难不难、手上的答案可不可信。</li>
<li><b>VoC-S</b> 每道题都读学到的价值：<b>有把握的题一次就停，没把握的题才加算力</b>；投票时更信可信的票。同样的平均 token，算力被挪到了真正需要的题上。</li>
<li>最硬的对比：1.7B 在约 1,000 token/题时 51.7% 对 43.9%（+7.8 pp）；0.6B 在 3,000 token 内 +4.4 pp。参数都在另一半题上选，没有用被评测的题调参。</li></ul>

<h3>训练出来的网络用在了多少题上</h3>
<table><tr><th>系统</th><th>学到的部件</th><th>被调用的题</th><th>由它决定的动作</th></tr>
<tr><td>v60 有界级联（旧主线）</td><td>Original70 价值网络 Q̂</td><td>0.1%</td><td>只在前面规则都失败时才用</td></tr>
<tr><td><b>VoC-S（新主模型）</b></td><td>隐状态价值探针</td><td><b>100%</b></td><td>{ER} 的题由它决定继续加算力，其余由它决定立刻作答；所有多答案的题由它加权投票</td></tr></table>

<h3>低预算备选：v60 有界级联（≈330 token/题）——以及为什么学到的网络只用了 0.1%</h3>
{v60flow}<p><b>坦白说：</b>v60 里“停不停”是<b>规则</b>（答案格式合格就停）决定的，不是学到的价值；86.7% 的题在第③步就停了，所以 Original70 的 Q̂ 只在 0.1% 的题上起作用。v60 的价值在于“又准又省”的低预算点，但它不是我们方法的主体。<b>下一步：</b>把 VoC-S 的探针接到 v60 第③步，用“答案可信度”代替“格式合格”来决定停不停——需要一次 GPU 前向任务提取 v60 答案的隐状态（约半天，需你批准）。</p>

<h3>现在“最好的模型”是哪一个</h3>
<table><tr><th>预算</th><th>最好的配置</th><th>开发集结果</th></tr>
<tr><td>≈ 330 token/题（低）</td><td>v60 有界级联（0.6B，单路径，温度 0）</td><td>43.3%（Original70 39.3%，734 token）；四选一格式</td></tr>
<tr><td>≈ 600–1,000 token</td><td><b>VoC-S</b>（1.7B）</td><td>45.1% @579 → 51.7% @995（最好固定 43.9%）</td></tr>
<tr><td>≈ 1,500–3,000 token</td><td><b>VoC-S</b>（1.7B）</td><td>54.1% @1,480 → 57.1% @2,892（最好固定 50.1–51.0%）</td></tr>
<tr><td>≈ 4,500 token（高）</td><td>1.7B · 思考 512 · T=0.6 · 8 样本 · 探针加权投票</td><td>59.3–59.4%（多数投票 51.7%）</td></tr></table>
<p class="mut">注意：v60 用四选一的“选项晚选择”，VoC-S 是自由作答（\\boxed{{}} 判分），两者在同一批 1,100 题上但格式不同，不能直接相减。</p>
</div>

'''
s=s[:i]+SYS+s[j:]
# training table
a='<tr><td>VoC 价值网络 Q̂（Original70，用于 A 层第⑤步）</td>'
assert s.count(a)==1; s=s.replace(a,'<tr><td>VoC 价值网络 Q̂（Original70；v60 第⑤步，只在 0.1% 的题上用到）</td>')
a='<tr><td>隐状态置信探针（B 层第④步）</td>'
assert s.count(a)==1; s=s.replace(a,'<tr><td><b>隐状态价值探针（VoC-S 的核心：决定作答/加算力，并给投票加权）</b></td>')
a='<tr><td>温度与停止阈值（B 层）</td><td>同上</td><td>多数投票准确率随 k、T 的表</td><td>T*(k) 读自定律②；τ 在一组值上扫，取前沿（不挑单点）</td></tr>'
assert s.count(a)==1; s=s.replace(a,'<tr><td>VoC-S 的 θ、τ、M 与思考阶梯</td><td>同上</td><td>每个配置的准确率与 token</td><td>温度读自定律②；θ ∈ {0.3…0.9}、τ ∈ {0.3…2.5}、M ∈ {2…9}，按预算在一半题上选、另一半评（嵌套）</td></tr>')
# stop rule
a='<li><b>B 层：</b>每采一个样本，按探针概率给答案累计分；领先答案比第二名多 τ 就停。τ 越小越省、越大越准，扫 τ 得到整条前沿。比“两票一致就停”更好，因为它知道哪一票更可信。</li>'
assert s.count(a)==1; s=s.replace(a,'<li><b>VoC-S（主模型）：</b>第一答的探针概率 p₁ ≥ θ 就停；否则每加一个答案，按探针概率给答案累计分，领先答案比第二名多 τ 就停，最多 M 个。θ、τ 越小越省、越大越准，按预算选。比“两票一致就停”更好，因为它知道哪一票更可信。</li>')
s=s.replace('<h3>随机采样（B 层）：样本少时要稳，样本多时要散</h3>','<h3>随机采样（VoC-S）：样本少时要稳，样本多时要散</h3>')
s=s.replace('<h3>随机选动作（A 层）：一个恒等式告诉我们为什么通常不该随机</h3>','<h3>随机选动作（v60 / Original70）：一个恒等式告诉我们为什么通常不该随机</h3>')
s=s.replace('<li><b>A 层：</b>答案一旦合格','<li><b>v60：</b>答案一旦合格')
# dec7 table: add VoC-S row first
a='<tr><th>结论</th><th>强度</th><th>证据</th><th>建议的写法</th></tr>\n'
assert s.count(a)==1
s=s.replace(a,a+'<tr><td><b>学到的随机 VoC 控制器（VoC-S）在同预算下胜过所有固定策略</b></td><td><span class="tag">强（开发，嵌套）</span><span class="tag mid">待独立题</span></td><td>1.7B 6/6 预算 +1.2～+7.8 pp；0.6B 5/6，−0.7～+4.4 pp；探针 100% 调用</td><td>作为主结果；写明参数在另一半题上选；附 fig_vocs.png</td></tr>\n')
a='<p><b>建议的 presentation 图：</b>① 右上角图（fig_upper_right.png）；'
assert s.count(a)==1; s=s.replace(a,'<p><b>建议的 presentation 图：</b>⓪ VoC-S 对固定策略（fig_vocs.png，第 2 节）；① 右上角图（fig_upper_right.png）；')
open(H,'w').write(s); print('ok',len(s))
