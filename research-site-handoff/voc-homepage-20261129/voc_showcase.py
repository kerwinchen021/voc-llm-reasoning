

# VoC (researcher 2026-11-29 16:42): large showcase right under the title — best results, best visualization,
# leaderboard and figure review. Numbers are copied from the published leaderboard data (11-27) and the v63
# weighted-stop analysis (11-29); all development data.
VOC_LEADERBOARD = (
    # name, gpu, accuracy, delta vs Original70 (pp), mean tokens, saving %, cells, ours, date
    ("v60 有界级联（上限 512）", "RTX 5090", 43.32, 4.07, 334, 54.0, "8/8", True, "2026-11-27"),
    ("v60 + 低置信度补跑（上限 416）", "RTX 5090", 42.70, 3.45, 327, 54.9, "8/8", True, "2026-11-27"),
    ("v60 有界级联（上限 512）", "RTX 4090", 43.14, 2.73, 333, 54.6, "11/12", True, "2026-11-27"),
    ("自洽投票 / ESC（×4）", "RTX 4090", 53.18, 12.89, 3921, -431.8, "0/8", False, "2026-11-27"),
    ("DEER 早停", "RTX 4090", 47.68, 7.39, 888, -20.5, "0/8", False, "2026-11-27"),
    ("CoDE-Stop", "RTX 4090", 46.43, 6.14, 766, -3.8, "0/8", False, "2026-11-27"),
    ("NoThinking（省一半档外部最好）", "RTX 4090", 30.86, -9.43, 194, 73.7, "0/8", False, "2026-11-27"),
)

# VoC (researcher 2026-11-30 23:37): put the current models on the leaderboard with dates. Free-form answers, same questions,
# same token accounting (thinking + answer tokens); "ours" rows chosen on one half of the questions, scored on the other.
VOC_BOARD_1130 = (
    # track, method, date, accuracy, tokens/question, ours
    ("1.7B · 1,100 题", "VoC-S（学到的隐状态价值，每题自适应）", "2026-11-30", 54.1, 1480, True),
    ("1.7B · 1,100 题", "VoC-S，预算 ≤1k", "2026-11-30", 51.7, 995, True),
    ("1.7B · 1,100 题", "多数投票 ×8（思考 512，T=1.0）", "2026-11-29", 52.0, 6215, False),
    ("1.7B · 1,100 题", "多数投票 ×8（思考 256，T=0.6）", "2026-11-29", 51.8, 4155, False),
    ("1.7B · 1,100 题", "固定升级：两票一致就停", "2026-11-29", 51.0, 2022, False),
    ("1.7B · 1,100 题 × 6 轨迹", "VoC-S，同一轨迹续写", "2026-12-01", 52.5, 994, True),
    ("1.7B · 1,100 题 × 6 轨迹", "置信度加权投票 + 早停（DeepConf 式复现）", "2026-12-01", 52.1, 2807, False),
    ("0.6B · 1,100 题 × 6 轨迹", "VoC-S，同一轨迹续写", "2026-12-01", 48.9, 1467, True),
    ("0.6B · 1,100 题 × 6 轨迹", "置信度加权投票 + 早停（DeepConf 式复现）", "2026-12-01", 47.6, 2597, False),
    ("1.7B · 200 题 × 2 轨迹", "停止思考 + 写完整答案，写完后隐状态决定何时停（试写不计 token）", "2026-12-01", 53.0, 548, True),
    ("1.7B · 200 题 × 2 轨迹", "固定思考长度后写完整答案（预算强制）", "2026-12-01", 44.7, 646, False),
    ("0.6B · 200 题 × 2 轨迹", "每个 token 一个小 Q 网络 + 学到何时取最高/何时抽", "2026-11-30", 38.5, 392, True),
    ("0.6B · 200 题 × 2 轨迹", "答案置信度早停（DEER 式），同 token 内最好的规则", "2026-11-30", 30.3, 347, False),
)


def voc_showcase(project):
    def entry(identity):
        return project.by_id.get(identity, {})
    viz, board, laws = entry("voc-best-viz-20261129"), entry("voc-replay-leaderboard"), entry("voc-report-laws-20261129")
    board2 = entry("voc-leaderboard-20261130")
    review = f"/projects/{project.slug}/figure-review"
    pending = len(active_review_entries(project, figure_entries(project)))
    tile = ('background:#fff;border:1px solid #d6dcd9;border-radius:14px;padding:22px 24px;'
            'display:flex;flex-direction:column;gap:10px')
    head = 'font-size:1.5rem;margin:0'
    big = 'font-size:2.3rem;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums'

    def picture(row, label):
        target = row.get("url")
        if not target:
            return ""
        image = row.get("previewUrl")
        body = (f'<img src="{e(image)}" alt="{e(label)}" loading="lazy" '
                f'style="width:100%;border:1px solid #e2e6e4;border-radius:10px;display:block">' if image else "")
        return f'<a href="{e(target)}">{body}</a>'

    rows = "".join(
        f'<tr style="{"background:#eef6f8" if ours else ""}"><td>{i}</td>'
        f'<td style="text-align:left;color:{"#1f5f8b" if ours else "#b23b2a"};font-weight:{600 if ours else 400}">{e(name)}</td>'
        f'<td style="text-align:left">{e(gpu)}</td><td>{acc:.1f}%</td><td>{delta:+.1f}</td><td>{tok:,}</td>'
        f'<td>{saving:+.0f}%</td><td><b>{e(cells)}</b></td><td>{e(date)}</td></tr>'
        for i, (name, gpu, acc, delta, tok, saving, cells, ours, date) in enumerate(VOC_LEADERBOARD, 1))
    table = ('<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:1.02rem;'
             'font-variant-numeric:tabular-nums;text-align:right" class="voc-board">'
             '<thead><tr style="color:#5d6c73"><th>#</th><th style="text-align:left">方法</th><th style="text-align:left">显卡</th>'
             '<th>准确率</th><th>比 Original70（pp）</th><th>平均 token</th><th>省 token</th><th>过门槛格子</th><th>日期</th></tr></thead>'
             f'<tbody>{rows}</tbody></table></div>'
             '<style>.voc-board td,.voc-board th{padding:9px 10px;border-bottom:1px solid #e6eae8;white-space:nowrap}</style>')
    results = (
        f'<article style="{tile};border-top:6px solid #2e7d4f"><h2 style="{head}">🏆 最佳结果</h2>'
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px">'
        f'<div><div class="meta">新主模型 · VoC-S（学到的探针决定每道题的算力）</div><div style="{big}">51.7% 对 43.9% · ≈1k token</div>'
        f'<p style="font-size:1.05rem;margin:.3rem 0">Qwen3-1.7B 同预算下 6/6 胜过最好的固定策略（+1.2 至 +7.8 pp；3k token 内 57.1%）；0.6B 5/6（−0.7 至 +4.4 pp）。'
        f'学到的探针在 100% 的题上调用，45–99% 的题由它决定继续加算力（v60 里学到的网络只用 0.1%）。</p></div>'
        f'<div><div class="meta">方向 1 · 高准确率下省 token</div><div style="{big}">+4.1 pp · 省 54%</div>'
        f'<p style="font-size:1.05rem;margin:.3rem 0">v60 有界级联（上限 512）：准确率 43.3%，Original70 39.3%；平均 334 token，Original70 725。'
        f'5090 上 8/8 格过门槛，4090 复现 11/12。</p></div>'
        f'<div><div class="meta">方向 2 · 随机推理（论文）</div><div style="{big}">+2.2 至 +7.7 pp</div>'
        f'<p style="font-size:1.05rem;margin:.3rem 0">18 个设定里隐状态加权投票全部胜过多数投票（最高 59.4%）；前沿斜率每翻倍从 +3.4–3.7 变成 +5.1–5.2 pp。</p></div>'
        f'<div><div class="meta">外部方法对照</div><div style="{big}">0 / 15 过门槛</div>'
        f'<p style="font-size:1.05rem;margin:.3rem 0">能省一半 token 的外部方法准确率都要掉 9–15 pp；投票类最准，但成本是 Original70 的 4–6.6 倍。</p></div>'
        f'</div><p class="meta">开发数据（MMLU-Pro + TabMWP 开发题）；正式结论待独立新题验证。</p>'
        f'<div class="actions">{link(entry("voc-method-20261130").get("url"), "方法与结论（主模型 VoC-S）", "button")}{link(laws.get("url"), "三条定律数据表", "button secondary")}</div></article>')
    visual = (
        f'<article style="{tile};border-top:6px solid #1f6f8b"><h2 style="{head}">📈 最佳可视化 · 随机推理的三条规律</h2>'
        f'<ol style="font-size:1.06rem;margin:0;padding-left:1.3rem;display:grid;gap:6px">'
        f'<li><b>再采一个样本的价值：</b>全错比例 = c·k<sup>−α</sup>，α = 0.36–0.44（0.6B）/ 0.29–0.34（1.7B），18 个设定全部吻合；样本翻倍，全错降到原来的 74–82%，投票多 2–4 个百分点。</li>'
        f'<li><b>什么时候随机：</b>最优温度随样本数上升：只采 1 次时 6 种设定里 5 种 T* = 0.3，采 8 次时 6 种全是 T* ≥ 0.6；T = 1.0 只在思考最长的 1.7B、k ≥ 3 时略好（≤ 0.5 个百分点）。</li>'
        f'<li><b>计算最优前沿：</b>最佳准确率 = 0.086 + 0.049·ln B（0.6B）/ 0.088 + 0.054·ln B（1.7B），R² ≈ 0.95；token 翻倍，多 3.4 / 3.7 个百分点；换成隐状态选择器后斜率变陡（0.074·ln B），token 翻倍多 5.1–5.2 个百分点；1.7B 约 1,040 token 就到 51.1%。</li></ol>'
        f'{picture(viz, "三条规律图")}'
        f'<div class="actions">{link(viz.get("url"), "打开交互大图", "button")}</div></article>')
    rows2 = "".join(
        f'<tr style="{"background:#fdf1ea" if ours else ""}"><td style="text-align:left">{e(tr)}</td>'
        f'<td style="text-align:left;color:{"#d0632a" if ours else "#5d6c73"};font-weight:{600 if ours else 400}">{e(name)}{"（我们）" if ours else ""}</td>'
        f'<td>{e(date)}</td><td>{acc:.1f}%</td><td>{tok:,}</td></tr>'
        for tr, name, date, acc, tok, ours in VOC_BOARD_1130)
    table2 = ('<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse;font-size:1.02rem;'
              'font-variant-numeric:tabular-nums;text-align:right" class="voc-board">'
              '<thead><tr style="color:#5d6c73"><th style="text-align:left">赛道</th><th style="text-align:left">方法</th><th>日期</th>'
              '<th>准确率</th><th>token/题</th></tr></thead>'
              f'<tbody>{rows2}</tbody></table></div>')
    leaderboard = (
        f'<article style="{tile};border-top:6px solid #d0632a"><h2 style="{head}">🥇 排行榜 · 随机推理赛道（2026-12-01 更新）</h2>'
        f'<div style="{big};color:#d0632a">+2.0 pp · 少用 76% token</div>'
        f'<p style="font-size:1.05rem;margin:0">Qwen3-1.7B：VoC-S 54.1% @ 1,480 token/题，对照里最好的 8 票多数投票 52.0% @ 6,215。'
        f'6 条轨迹同轨迹续写：1.7B 52.5% @ 994 对 DeepConf 式 52.1% @ 2,807（少 65%）；0.6B 48.9% @ 1,467 对 47.6% @ 2,597（少 44%）。停止思考后写完整答案（试写不计 token）：1.7B 53.0% @ 548 对固定思考长度 44.7% @ 646。每个 token 一个小 Q 网络在 ≤400 token 时 38.5%，同 token 内最好的规则 30.3%。'
        f'同一批开发题、同一 token 记账；我们的参数在另一半题上选。</p>{table2}'
        f'{picture(board2, "随机推理赛道排行榜图")}'
        f'<div class="actions">{link(board2.get("url"), "打开随机推理赛道排行榜（可悬停、按赛道）", "button")}</div>'
        f'<h3 style="margin:14px 0 4px">v60 四选一赛道（2026-11-27）</h3>'
        f'<p style="font-size:1.0rem;margin:0">同一模型（Qwen3-0.6B）、同一批开发题、每个方法只和同一张显卡上的 Original70 比。'
        f'门槛：每一格准确率 ≥ +0.10 pp 且省 ≥ 50% token。蓝色是我们，红色是外部方法。</p>{table}'
        f'{picture(board, "排行榜散点图")}'
        f'<div class="actions">{link(board.get("url"), "打开 v60 完整排行榜（可排序、看每格）", "button secondary")}</div></article>')
    figures = (
        f'<article style="{tile};border-top:6px solid #7a4fa0"><h2 style="{head}">🖼 图片审核</h2>'
        f'<div style="{big}">{pending} 张待审</div>'
        f'<p style="font-size:1.05rem;margin:0">逐张打开原图、读图说明（怎么读、坐标与图例、能读出什么），并可留言。论文图改完后在这里复审。</p>'
        f'<div class="actions">{link(review, "打开图片审核", "button")}'
        f'{link(review + "?view=history", "历史与参考图", "button secondary")}</div></article>')
    return ('<section style="margin:18px 0 26px;display:grid;gap:20px">'
            f'{results}<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px">'
            f'{visual}{figures}</div>{leaderboard}</section>')
